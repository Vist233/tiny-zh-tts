"""
Export TinyZhTTS v2 (<1MB) and run full benchmark:
- Exact sizes (raw + brotli-11) for INT8 ONNX, .tzts, zh_lexicon.json
- 1-thread CPU RTF (x real-time)
- Whisper-medium Chinese CER on TEST-50:
  * Teacher (Kokoro-82M-v1.1-zh, 325 MB)
  * Student FP32 (with standalone ChineseFrontend AND with Kokoro exact IDs)
  * Student INT8 (< 1 MB, with standalone zero-dep ChineseFrontend!)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tiny_zh_tts.infer import TinyZhTTSOnnx
from tiny_zh_tts.model import TinyZhTTS, TinyZhTTSConfig
from tiny_zh_tts.quantize import export_onnx, export_tzts_binary


def ed(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[len(b)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--test-meta", type=str, default="/root/zh_tts_data_v2/test_meta.json")
    ap.add_argument("--export-dir", type=str, default="/root/zh_tts_export_v2")
    args = ap.parse_args()

    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    samples_dir = export_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if ck["cfg"].get("arch") == "vocos_v8_adaln":
        from tiny_zh_tts.model_v8 import TinyZhTTSV8, TinyZhTTSV8Config
        cfg = TinyZhTTSV8Config(**ck["cfg"])
        model = TinyZhTTSV8(cfg)
    else:
        cfg = TinyZhTTSConfig(**ck["cfg"])
        model = TinyZhTTS(cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"Loaded {args.ckpt} (epoch={ck.get('epoch')}, params={model.count_parameters():,})")

    sizes = export_onnx(model, export_dir, quantize_int8=True)
    sizes["tzts_raw"] = export_tzts_binary(model, export_dir / "tiny_zh_tts.tzts")

    lex_src = Path(__file__).resolve().parent.parent / "models" / "zh_lexicon.json"
    if lex_src.is_file():
        (export_dir / "zh_lexicon.json").write_bytes(lex_src.read_bytes())
        sizes["lexicon_raw"] = lex_src.stat().st_size

    try:
        import brotli
        for name in ("encoder_int8.onnx", "decoder_int8.onnx", "tiny_zh_tts.tzts", "zh_lexicon.json"):
            fp = export_dir / name
            if fp.is_file():
                sizes[f"{name}_br11"] = len(brotli.compress(fp.read_bytes(), quality=11))
        sizes["total_int8_br11"] = sizes.get("encoder_int8.onnx_br11", 0) + sizes.get("decoder_int8.onnx_br11", 0)
    except ImportError:
        pass

    print("=== EXPORT SIZES ===")
    for k, v in sizes.items():
        print(f"  {k:28s}: {v/1024:7.1f} KB ({v/(1024*1024):.3f} MB)")

    with open(args.test_meta, "r", encoding="utf-8") as f:
        test_meta = json.load(f)

    runner_int8 = TinyZhTTSOnnx(export_dir, use_int8=True, threads=1)
    runner_fp32 = TinyZhTTSOnnx(export_dir, use_int8=False, threads=1)
    runner_int8.synth("你好世界。")
    runner_fp32.synth("你好世界。")

    int8_wavs, int8_kokoro_wavs, fp32_wavs, teacher_wavs, texts = [], [], [], [], []
    tot_audio_sec, tot_cpu_sec = 0.0, 0.0

    for idx, item in enumerate(test_meta):
        txt = item["text"]
        texts.append(txt)
        teacher_wavs.append(item["wav"])

        w_q, dt_q = runner_int8.synth(txt)
        w_f, _ = runner_fp32.synth(txt)
        tot_audio_sec += len(w_q) / cfg.sr
        tot_cpu_sec += dt_q

        p_q = samples_dir / f"int8_{idx:03d}.wav"
        p_f = samples_dir / f"fp32_{idx:03d}.wav"
        sf.write(str(p_q), w_q, cfg.sr)
        sf.write(str(p_f), w_f, cfg.sr)
        int8_wavs.append(str(p_q))
        fp32_wavs.append(str(p_f))

        if item.get("kokoro_ids"):
            w_qk, _ = runner_int8.synth_ids(item["kokoro_ids"])
            p_qk = samples_dir / f"int8_k_{idx:03d}.wav"
            sf.write(str(p_qk), w_qk, cfg.sr)
            int8_kokoro_wavs.append(str(p_qk))

    rtf_x = tot_audio_sec / max(tot_cpu_sec, 1e-6)
    print(f"\n1-thread CPU speed (INT8 ONNX): {rtf_x:.1f}x real-time ({tot_audio_sec:.1f}s audio in {tot_cpu_sec:.2f}s)")

    metrics = {
        "params": model.count_parameters(),
        "sizes_bytes": sizes,
        "cpu_1thread_x_realtime": round(rtf_x, 2),
        "n_test": len(texts),
    }

    from faster_whisper import WhisperModel
    from opencc import OpenCC
    cc = OpenCC("t2s")
    def zh_only(s): return "".join(re.findall(r"[\u4e00-\u9fff]", cc.convert(s)))
    def cer(refs, hyps):
        return sum(ed(zh_only(r), zh_only(h)) for r, h in zip(refs, hyps)) / max(sum(len(zh_only(r)) for r in refs), 1)

    asr = WhisperModel("medium", device="cuda", compute_type="float16")
    def run_asr(paths):
        out = []
        for p in paths:
            w, sr = sf.read(p, dtype="float32")
            if sr != 16000:
                t = torch.from_numpy(w).view(1, 1, -1)
                w = F.interpolate(t, size=int(round(len(w) * 16000 / sr)), mode="linear", align_corners=False).view(-1).numpy()
            segs, _ = asr.transcribe(w, language="zh", beam_size=3, vad_filter=False)
            out.append("".join(s.text for s in segs))
        return out

    h_t = run_asr(teacher_wavs)
    h_f = run_asr(fp32_wavs)
    h_q = run_asr(int8_wavs)
    ct, cf, cq = cer(texts, h_t), cer(texts, h_f), cer(texts, h_q)
    metrics["cer_teacher_kokoro82m"] = round(ct * 100, 2)
    metrics["cer_student_fp32"] = round(cf * 100, 2)
    metrics["cer_student_int8_standalone_fe"] = round(cq * 100, 2)

    print(f"\nTeacher (Kokoro-82M-v1.1-zh, 325 MB)   CER: {ct*100:.2f}%")
    print(f"Student FP32 (standalone 25KB FE)      CER: {cf*100:.2f}%")
    print(f"Student INT8 (<1 MB, standalone FE)    CER: {cq*100:.2f}%")

    if len(int8_kokoro_wavs) == len(texts):
        h_qk = run_asr(int8_kokoro_wavs)
        cqk = cer(texts, h_qk)
        metrics["cer_student_int8_kokoro_fe"] = round(cqk * 100, 2)
        print(f"Student INT8 (<1 MB, misaki[zh] FE)    CER: {cqk*100:.2f}%")

    print("\n=== SAMPLE TRANSCRIPTIONS ===")
    for k in range(min(8, len(texts))):
        print(f"[{k}] REF : {texts[k]}")
        print(f"[{k}] TCH : {cc.convert(h_t[k])}")
        print(f"[{k}] INT8: {cc.convert(h_q[k])}")

    with open(export_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"\nSaved metrics to {export_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
