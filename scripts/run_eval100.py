"""
Run the frozen Eval-100 stratified benchmark (CER + 4D acoustic audit + UTMOS + Golden-12 blind A/B bundle).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tiny_zh_tts.infer import TinyZhTTSOnnx


def ed(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, len(b) + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return dp[len(b)]


def gen_teacher(eval_items, out_dir: Path, voice: str = "zf_001"):
    from kokoro import KPipeline
    out_dir.mkdir(parents=True, exist_ok=True)
    pipe = KPipeline(lang_code="z", repo_id="hexgrad/Kokoro-82M-v1.1-zh")
    for it in eval_items:
        p = out_dir / f"teacher_{it['id']:03d}.wav"
        if p.is_file():
            continue
        chunks = [audio for _, _, audio in pipe(it["text"], voice=voice, speed=1.0)]
        wav = np.concatenate(chunks) if chunks else np.zeros(2400, dtype=np.float32)
        sf.write(str(p), wav.astype(np.float32), 24000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=str, default="eval/eval_100.json")
    ap.add_argument("--export-dir", type=str, required=True, help="Export dir with encoder_int8.onnx / decoder_int8.onnx")
    ap.add_argument("--out-dir", type=str, required=True, help="Where to save Eval-100 WAVs & report")
    ap.add_argument("--teacher-dir", type=str, default="", help="Dir with teacher_000.wav..teacher_099.wav")
    ap.add_argument("--gen-teacher", action="store_true", help="Generate Kokoro-82M teacher WAVs into --teacher-dir if missing")
    ap.add_argument("--label", type=str, default="student")
    ap.add_argument("--skip-asr", action="store_true")
    args = ap.parse_args()

    with open(args.eval_json, "r", encoding="utf-8") as f:
        eval_items = json.load(f)

    out_dir = Path(args.out_dir)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if args.gen_teacher and args.teacher_dir:
        gen_teacher(eval_items, Path(args.teacher_dir))

    runner = TinyZhTTSOnnx(args.export_dir, use_int8=True, threads=1)
    runner.synth("你好世界。")
    tot_audio, tot_cpu = 0.0, 0.0
    s_paths = []
    for it in eval_items:
        w, dt = runner.synth(it["text"])
        tot_audio += len(w) / 24000.0
        tot_cpu += dt
        p = wav_dir / f"int8_{it['id']:03d}.wav"
        sf.write(str(p), w, 24000)
        s_paths.append(str(p))

    rtf_x = tot_audio / max(tot_cpu, 1e-6)
    report = {"label": args.label, "n": len(eval_items), "cpu_1thread_x_realtime": round(rtf_x, 2)}
    print(f"[{args.label}] Eval-100 synth done: {rtf_x:.1f}x RT ({tot_audio:.1f}s in {tot_cpu:.2f}s)", flush=True)

    if not args.skip_asr:
        from faster_whisper import WhisperModel
        from opencc import OpenCC
        cc = OpenCC("t2s")
        zh_only = lambda s: "".join(re.findall(r"[\u4e00-\u9fff]", cc.convert(s)))
        asr = WhisperModel("medium", device="cuda" if torch.cuda.is_available() else "cpu", compute_type="float16" if torch.cuda.is_available() else "int8")
        hyps = []
        for p in s_paths:
            w, sr = sf.read(p, dtype="float32")
            if sr != 16000:
                t = torch.from_numpy(w).view(1, 1, -1)
                w = F.interpolate(t, size=int(round(len(w) * 16000 / sr)), mode="linear", align_corners=False).view(-1).numpy()
            segs, _ = asr.transcribe(w, language="zh", beam_size=3, vad_filter=False)
            hyps.append("".join(s.text for s in segs))

        tot_err, tot_len = 0, 0
        b_err, b_len = defaultdict(int), defaultdict(int)
        for it, h in zip(eval_items, hyps):
            r_zh, h_zh = zh_only(it["text"]), zh_only(h)
            e = ed(r_zh, h_zh)
            tot_err += e
            tot_len += len(r_zh)
            b_err[it["bucket"]] += e
            b_len[it["bucket"]] += len(r_zh)
        report["cer_overall_pct"] = round(100.0 * tot_err / max(tot_len, 1), 2)
        report["cer_by_bucket_pct"] = {b: round(100.0 * b_err[b] / max(b_len[b], 1), 2) for b in b_len}
        print(f"[{args.label}] Eval-100 CER: {report['cer_overall_pct']:.2f}% | by_bucket={report['cer_by_bucket_pct']}", flush=True)

    audit_json = out_dir / "audit_eval100.json"
    cmd = [
        sys.executable, str(Path(__file__).resolve().parent / "audit_audio.py"),
        "--eval-json", args.eval_json,
        "--student-dir", str(wav_dir),
        "--label", args.label,
        "--out-json", str(audit_json),
    ]
    if args.teacher_dir:
        cmd.extend(["--teacher-dir", args.teacher_dir])
    subprocess.run(cmd, check=False)
    if audit_json.is_file():
        report["audit"] = json.loads(audit_json.read_text(encoding="utf-8"))

    (out_dir / "eval100_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Eval-100 report to {out_dir / 'eval100_report.json'}", flush=True)


if __name__ == "__main__":
    main()
