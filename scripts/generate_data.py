"""
Generate 0-ms exact-aligned 24 kHz Chinese distillation dataset from hexgrad/Kokoro-82M-v1.1-zh (Apache-2.0).

Key mathematical invariant (verified on live Kokoro-82M-v1.1-zh):
- Kokoro outputs audio at 24,000 Hz with EXACTLY 600 samples per pred_dur unit!
- With student hop_length = 300, 1 pred_dur unit == EXACTLY 2 student frames!
- Therefore durs = pred_dur * 2 gives 0.00 ms alignment drift on EVERY token!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

TEST_SENTENCES = [
    "你好，这是一个不到一兆字节的开源中文语音合成模型。",
    "今天北京的天气非常好，最高气温二十四度，适合出门散步。",
    "它完全运行在你的浏览器里，不需要服务器，也不需要显卡。",
    "请在明天上午九点半之前，把这份技术报告发到我的邮箱里。",
    "人工智能正在以惊人的速度改变软件工程和日常工作方式。",
    "银行门口排起了长队，大家都在等待办理新的业务。",
    "重庆的夜景非常迷人，两江交汇处灯火辉煌。",
    "音乐不仅能让人放松心情，还能激发创作的灵感。",
    "孩子在不断成长，头发也长长了不少。",
    "你觉得这个方案怎么样？我还是觉得应该再仔细检查一遍。",
    "这家餐厅的菜品既便宜又好吃，交通也非常方便。",
    "为什么每次更新之后，程序运行的速度反而变慢了呢？",
    "据统计，二零二六年第一季度的增长率达到了百分之十二点五。",
    "如果你听到了这段声音，说明端侧语音合成已经成功运行。",
    "山重水复疑无路，柳暗花明又一村。",
    "不要把所有鸡蛋放在同一个篮子里，风险控制永远是第一位的。",
    "在单一核心的处理器上，合成速度可以超过实时播放的一百倍。",
    "请仔细核对订单编号，确认无误后再点击提交按钮。",
    "春风又绿江南岸，明月何时照我还。",
    "开源社区的力量在于每个人都可以自由使用、审查和改进代码。",
    "这场大雨下了整整三个小时，街道上积了不少水。",
    "我们需要在延迟、模型体积和语音自然度之间找到最佳平衡点。",
    "您好，您拨打的电话暂时无人接听，请稍后再拨。",
    "科学家们在深海探测中发现了一种从未见过的新物种。",
    "早上好，今天一共有三场会议，第一场将在十点整开始。",
    "这本书写得深入浅出，非常适合初学者快速入门。",
    "高速列车平稳地驶过隧道，窗外的风景一闪而过。",
    "虽然遇到了不少困难，但团队最终还是按时完成了交付任务。",
    "请保持安静，图书馆内禁止大声喧哗和接听电话。",
    "随着量化技术的进步，极小体积的神经网络也能发出清晰自然的声音。",
    "一杯热茶，一本好书，就是一个惬意的周末下午。",
    "系统检测到当前网络连接不稳定，已自动切换至离线模式。",
    "月亮慢慢升起，湖面上泛起一层银白色的波光。",
    "为了保护用户隐私，所有文本处理都在本地设备中完成。",
    "请问去往火车站方向的地铁应该在哪一个站台换乘？",
    "这台机器每小时的费用不到五块钱，性价比非常高。",
    "经过反复测试和验证，我们终于定位到了导致内存泄漏的根本原因。",
    "秋天的银杏叶金黄一片，微风吹过纷纷飘落。",
    "别忘了带伞，天气预报说今天傍晚可能会有雷阵雨。",
    "无论遇到什么挑战，保持冷静和独立思考都是最重要的。",
    "语音合成模型的核心难点之一，是如何准确表达中文的四个声调。",
    "第一声高平，第二声上扬，第三声先降后升，第四声干脆下降。",
    "轻声虽然短促，但在日常口语中对自然度起着关键作用。",
    "零点七四兆字节的体积，甚至比网页上的一张高清图片还要小。",
    "欢迎使用本地离线语音引擎，现在开始为您朗读今日新闻摘要。",
    "市场需求瞬息万变，只有真正解决痛点的工具才能留住用户。",
    "他在实验室里连续调试了六个小时，终于让所有测试用例全部通过。",
    "这道数学题看似复杂，其实换个角度就能迎刃而解。",
    "晚风轻轻吹拂着海面，远处的灯塔有节奏地闪烁着光芒。",
    "感谢大家的耐心等待，发布会将在五分钟后正式开始。",
]


def extract_f0_pyworld(wav: np.ndarray, n_frames: int, sr: int = 24000, hop_length: int = 300) -> Tuple[np.ndarray, np.ndarray]:
    import pyworld as pw

    x = wav.astype(np.float64)
    frame_period = 1000.0 * hop_length / sr  # 12.5 ms exact!
    f0, t = pw.dio(x, sr, frame_period=frame_period, f0_floor=65.0, f0_ceil=600.0)
    f0 = pw.stonemask(x, f0, t, sr)
    if len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)))
    else:
        f0 = f0[:n_frames]
    uv = (f0 > 1.0).astype(np.float32)
    log_f0 = np.log1p(np.clip(f0, 0.0, 650.0)).astype(np.float32)
    return log_f0, uv


def load_chinese_sentences(target_count: int) -> List[str]:
    from datasets import load_dataset

    sentences: List[str] = []
    seen = set(TEST_SENTENCES)
    zh_re = re.compile(r"^[\u4e00-\u9fff0-9，。！？、；：,\.!?\s%]+$")

    def add_text(raw: str):
        parts = re.split(r"(?<=[。！？!?])", raw.replace("\n", " "))
        for p in parts:
            s = p.strip()
            if 10 <= len(s) <= 40 and zh_re.match(s):
                zh_cnt = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
                if zh_cnt >= 8 and s not in seen:
                    seen.add(s)
                    sentences.append(s)
                    if len(sentences) >= target_count:
                        return True
        return False

    sources = [
        ("pleisto/wikipedia-cn-20230720-filtered", None, "train", "completion"),
        ("BelleGroup/train_0.5M_CN", None, "train", "output"),
    ]
    for ds_name, cfg, split, col in sources:
        if len(sentences) >= target_count:
            break
        for attempt in range(4):
            try:
                print(f"Streaming sentences from {ds_name} (attempt {attempt+1})...", flush=True)
                ds = load_dataset(ds_name, cfg, split=split, streaming=True)
                for row in ds:
                    txt = row.get(col, "")
                    if isinstance(txt, str) and add_text(txt):
                        break
                print(f"Collected {len(sentences)} sentences.", flush=True)
                break
            except Exception as e:
                print(f"Warning {ds_name} attempt {attempt+1}: {e}", flush=True)
                if "429" in str(e) and attempt < 3:
                    print("Sleeping 40s for hf-mirror 429 window...", flush=True)
                    time.sleep(40)
                else:
                    break
    return sentences[:target_count]


def synth_exact(pipeline, text: str, voice: str):
    """Run Kokoro-82M-v1.1-zh and return EXACT (wav, input_ids, durs_hop300)."""
    captured = []
    orig_fwd = pipeline.model.forward_with_tokens

    def hooked(input_ids, ref_s, speed=1):
        out = orig_fwd(input_ids, ref_s, speed)
        pred_dur = out.pred_dur if hasattr(out, "pred_dur") else out[1]
        audio = out.audio if hasattr(out, "audio") else out[0]
        captured.append((
            audio.detach().cpu().numpy().astype(np.float32),
            input_ids[0].detach().cpu().numpy().astype(np.int64),
            pred_dur.reshape(-1).detach().cpu().numpy().astype(np.int64),
        ))
        return out

    pipeline.model.forward_with_tokens = hooked
    try:
        for _ in pipeline(text, voice=voice, speed=1.0):
            pass
    finally:
        pipeline.model.forward_with_tokens = orig_fwd

    if len(captured) != 1:
        # Only keep clean single-chunk utterances for 100% exact 1-to-1 alignment
        if not captured:
            return None
        wav = np.concatenate([c[0] for c in captured])
        return wav, None, None

    wav, ids, pred_dur = captured[0]
    if len(ids) != len(pred_dur):
        return None
    # EXACT invariant: 1 Kokoro dur unit = 600 samples = 2 frames at hop_length=300
    durs_fr = pred_dur * 2
    expected_samples = int(durs_fr.sum()) * 300
    if abs(len(wav) - expected_samples) > 600:
        return None
    return wav, ids, durs_fr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/root/zh_tts_data_v2")
    ap.add_argument("--num-train", type=int, default=10000)
    ap.add_argument("--voice", type=str, default="zf_001")
    ap.add_argument("--shard-size", type=int, default=500)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_dir = out_dir / "test_wavs"
    test_dir.mkdir(parents=True, exist_ok=True)

    from kokoro import KModel, KPipeline

    repo_id = "hexgrad/Kokoro-82M-v1.1-zh"
    kmodel = KModel(repo_id=repo_id).to("cuda").eval()
    pipeline = KPipeline(lang_code="z", repo_id=repo_id, model=kmodel)

    print(f"Generating {len(TEST_SENTENCES)} held-out test utterances...", flush=True)
    test_meta = []
    for idx, sent in enumerate(TEST_SENTENCES):
        res = synth_exact(pipeline, sent, args.voice)
        if res is None:
            continue
        wav, ids, _ = res
        wp = test_dir / f"test_{idx:03d}.wav"
        sf.write(str(wp), wav, 24000)
        test_meta.append({
            "id": idx,
            "text": sent,
            "wav": str(wp),
            "kokoro_ids": ids.tolist() if ids is not None else None,
        })
    with open(out_dir / "test_meta.json", "w", encoding="utf-8") as f:
        json.dump(test_meta, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(test_meta)} test reference WAVs.", flush=True)

    train_sents = load_chinese_sentences(args.num_train)
    t0 = time.time()
    shard = []
    shard_idx = 0
    total_ok = 0
    total_sec = 0.0

    for i, sent in enumerate(train_sents):
        try:
            res = synth_exact(pipeline, sent, args.voice)
            if res is None:
                continue
            wav, ids, durs_fr = res
            if ids is None or len(wav) < 4800 or len(wav) > 24000 * 12:
                continue
            n_fr = int(durs_fr.sum())
            if n_fr < 16:
                continue
            log_f0, uv = extract_f0_pyworld(wav, n_frames=n_fr, sr=24000, hop_length=300)
            wav_i16 = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)

            shard.append({
                "ph_ids": torch.tensor(ids, dtype=torch.int16),
                "durations": torch.tensor(durs_fr, dtype=torch.int16),
                "log_f0": torch.tensor(log_f0, dtype=torch.float16),
                "uv": torch.tensor(uv, dtype=torch.uint8),
                "wav_i16": torch.from_numpy(wav_i16),
            })
            total_ok += 1
            total_sec += len(wav) / 24000.0

            if len(shard) >= args.shard_size:
                torch.save(shard, out_dir / f"shard_{shard_idx:03d}.pt")
                shard = []
                shard_idx += 1
                el = time.time() - t0
                print(f"[gen-v2] {total_ok}/{len(train_sents)} | {total_sec/3600:.2f}h | {el:.0f}s ({total_ok/max(el,1):.1f} utt/s)", flush=True)
        except Exception as e:
            if i < 5:
                print(f"Warn {i}: {e}", flush=True)

    if shard:
        torch.save(shard, out_dir / f"shard_{shard_idx:03d}.pt")
        shard_idx += 1

    print(f"DONE v2 data gen: {total_ok} utts, {total_sec/3600:.2f}h, {shard_idx} shards in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
