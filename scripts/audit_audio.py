"""
Comprehensive 4-Dimension Audio Quality & Differential Audit for TinyZhTTS.

Measures beyond CER (so robotic/mechanical voices NEVER slip through):
1. UTMOS22-strong Neural Naturalness MOS (1.0 - 5.0, higher = more human)
2. Spectral Band Balance: 0-500 Hz (mud/boom), 1-4 kHz (formants), 4-12 kHz (presence), 8-12 kHz (air)
3. Voiced HNR (dB) + Spectral Flatness + Waveform Crest/Peakiness (catches periodic metallic buzz)
4. Prosody & Tone Dynamics: F0 Mean / Std / p90-p10 Range / |delta-F0| p90 (catches flat robotic tones)
5. Optional per-bucket breakdown when --eval-json (e.g. eval/eval_100.json) is provided
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import soundfile as sf
import torch


def estimate_hnr_db(wav: np.ndarray, sr: int = 24000) -> float:
    """Autocorrelation-based voiced Harmonic-to-Noise Ratio (dB) over 25ms frames."""
    win_len = int(0.025 * sr)
    hop = int(0.0125 * sr)
    min_lag = int(sr / 500.0)  # 500 Hz
    max_lag = int(sr / 70.0)   # 70 Hz
    if len(wav) < win_len + max_lag:
        return 0.0
    hnrs = []
    e_thresh = float(np.mean(wav ** 2) * 0.15 + 1e-8)
    for start in range(0, len(wav) - win_len, hop):
        frame = wav[start : start + win_len]
        frame = frame - np.mean(frame)
        r0 = float(np.dot(frame, frame))
        if r0 / win_len < e_thresh:
            continue
        ac = np.correlate(frame, frame, mode="full")[win_len - 1 :]
        seg = ac[min_lag : min(max_lag, len(ac))]
        if len(seg) == 0:
            continue
        r_max = float(np.max(seg)) / (r0 + 1e-10)
        r_max = min(max(r_max, 1e-4), 0.9999)
        hnrs.append(10.0 * np.log10(r_max / (1.0 - r_max)))
    return float(np.median(hnrs)) if hnrs else 0.0


def audio_acoustic_stats(wav: np.ndarray, sr: int = 24000) -> Dict[str, float]:
    wav = wav.astype(np.float32)
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    peak = float(np.max(np.abs(wav)) + 1e-12)
    crest_db = float(20.0 * np.log10(peak / rms))

    n_fft = 1024
    hop = 256
    win = np.hanning(n_fft).astype(np.float32)
    wav_p = np.pad(wav, (0, max(0, n_fft - len(wav))))
    n_fr = max(1, (len(wav_p) - n_fft) // hop + 1)
    frames = np.lib.stride_tricks.as_strided(
        wav_p, shape=(n_fr, n_fft), strides=(hop * wav_p.strides[0], wav_p.strides[0])
    )
    spec = np.abs(np.fft.rfft(frames * win[None, :], n=n_fft, axis=1)) ** 2 + 1e-10
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    tot_e = float(np.sum(spec))
    lf_ratio = float(np.sum(spec[:, freqs < 500.0]) / tot_e)
    mf_ratio = float(np.sum(spec[:, (freqs >= 1000.0) & (freqs < 4000.0)]) / tot_e)
    hf_ratio = float(np.sum(spec[:, freqs >= 4000.0]) / tot_e)
    air_ratio = float(np.sum(spec[:, freqs >= 8000.0]) / tot_e)

    gm = np.exp(np.mean(np.log(spec), axis=1))
    am = np.mean(spec, axis=1)
    flatness = float(np.mean(gm / (am + 1e-10)))

    fr_rms = np.sqrt(np.mean((frames * win[None, :]) ** 2, axis=1) + 1e-12)
    voiced_rms = fr_rms[fr_rms > np.percentile(fr_rms, 25)]
    env_peakiness = (
        float(np.percentile(voiced_rms, 95) / (np.median(voiced_rms) + 1e-8))
        if len(voiced_rms) > 2
        else 1.0
    )

    hnr_db = estimate_hnr_db(wav, sr)

    import pyworld as pw
    f0, t = pw.dio(wav.astype(np.float64), sr, frame_period=12.5, f0_floor=65.0, f0_ceil=600.0)
    f0 = pw.stonemask(wav.astype(np.float64), f0, t, sr)
    vf0 = f0[f0 > 1.0]
    f0_mean = float(np.mean(vf0)) if len(vf0) > 0 else 0.0
    f0_std = float(np.std(vf0)) if len(vf0) > 0 else 0.0
    f0_range = float(np.percentile(vf0, 90) - np.percentile(vf0, 10)) if len(vf0) > 4 else 0.0
    voiced_pair = (f0[1:] > 1.0) & (f0[:-1] > 1.0)
    f0_delta_p90 = (
        float(np.percentile(np.abs(f0[1:] - f0[:-1])[voiced_pair], 90))
        if np.any(voiced_pair)
        else 0.0
    )
    voiced_ratio = float(len(vf0) / max(len(f0), 1))

    return {
        "crest_db": crest_db,
        "lf_ratio_0_500": lf_ratio,
        "mf_ratio_1k_4k": mf_ratio,
        "hf_ratio_4k_12k": hf_ratio,
        "air_ratio_8k_12k": air_ratio,
        "spectral_flatness": flatness,
        "env_peakiness": env_peakiness,
        "hnr_db": hnr_db,
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "f0_range_p90_p10": f0_range,
        "f0_delta_p90_hz": f0_delta_p90,
        "voiced_ratio": voiced_ratio,
    }


def score_utmos_list(wav_paths: List[str], device: str = "cuda") -> Optional[List[float]]:
    """Compute per-utterance UTMOS22-strong perceptual MOS (1-5) if available."""
    import os
    if os.environ.get("SKIP_UTMOS") == "1":
        return None
    try:
        predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
        scores = []
        with torch.no_grad():
            for p in wav_paths:
                w, sr = sf.read(p, dtype="float32")
                t = torch.from_numpy(w).unsqueeze(0).to(device)
                sc = predictor(t, sr)
                scores.append(float(sc.item()))
        return scores
    except Exception as e:
        print(f"[warn] UTMOS unavailable: {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-meta", type=str, default="", help="test_meta.json with teacher wav paths")
    ap.add_argument("--eval-json", type=str, default="", help="Optional stratified eval_100.json for bucket breakdown")
    ap.add_argument("--teacher-dir", type=str, default="", help="Optional dir with teacher_000.wav ... (used with --eval-json)")
    ap.add_argument("--student-dir", type=str, required=True, help="Directory with int8_000.wav ...")
    ap.add_argument("--prefix", type=str, default="int8", help="Student wav prefix (default: int8)")
    ap.add_argument("--label", type=str, default="student")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    buckets: List[str] = []
    if args.test_meta:
        with open(args.test_meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        t_paths = [m["wav"] for m in meta]
        s_paths = [str(Path(args.student_dir) / f"{args.prefix}_{i:03d}.wav") for i in range(len(meta))]
        buckets = [m.get("bucket", "all") for m in meta]
    elif args.eval_json:
        with open(args.eval_json, "r", encoding="utf-8") as f:
            ev = json.load(f)
        s_paths = [str(Path(args.student_dir) / f"{args.prefix}_{it['id']:03d}.wav") for it in ev]
        t_paths = (
            [str(Path(args.teacher_dir) / f"teacher_{it['id']:03d}.wav") for it in ev]
            if args.teacher_dir
            else []
        )
        buckets = [it.get("bucket", "all") for it in ev]
    else:
        raise ValueError("Provide either --test-meta or --eval-json")

    s_stats = [audio_acoustic_stats(*sf.read(p, dtype="float32")) for p in s_paths]
    t_stats = [audio_acoustic_stats(*sf.read(p, dtype="float32")) for p in t_paths] if t_paths else None

    keys = list(s_stats[0].keys())
    summary: Dict = {"label": args.label, "n": len(s_stats), "student": {}}
    if t_stats:
        summary["teacher"] = {}
        summary["diff_student_minus_teacher"] = {}

    for k in keys:
        sm = float(np.mean([x[k] for x in s_stats]))
        summary["student"][k] = round(sm, 4)
        if t_stats:
            tm = float(np.mean([x[k] for x in t_stats]))
            summary["teacher"][k] = round(tm, 4)
            summary["diff_student_minus_teacher"][k] = round(sm - tm, 4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    s_mos_list = score_utmos_list(s_paths, device=device)
    t_mos_list = score_utmos_list(t_paths, device=device) if t_paths else None
    if s_mos_list is not None:
        summary["utmos_student"] = round(float(np.mean(s_mos_list)), 3)
        if t_mos_list is not None:
            summary["utmos_teacher"] = round(float(np.mean(t_mos_list)), 3)
            summary["utmos_gap"] = round(summary["utmos_student"] - summary["utmos_teacher"], 3)

    if len(set(buckets)) > 1:
        by_b = defaultdict(list)
        for i, b in enumerate(buckets):
            by_b[b].append(i)
        summary["by_bucket"] = {}
        for b, idxs in by_b.items():
            entry = {
                "n": len(idxs),
                "air_8k_12k": round(float(np.mean([s_stats[i]["air_ratio_8k_12k"] for i in idxs])), 5),
                "hnr_db": round(float(np.mean([s_stats[i]["hnr_db"] for i in idxs])), 2),
                "f0_range": round(float(np.mean([s_stats[i]["f0_range_p90_p10"] for i in idxs])), 1),
            }
            if s_mos_list is not None:
                entry["utmos_student"] = round(float(np.mean([s_mos_list[i] for i in idxs])), 3)
            if t_mos_list is not None:
                entry["utmos_teacher"] = round(float(np.mean([t_mos_list[i] for i in idxs])), 3)
                entry["utmos_gap"] = round(entry["utmos_student"] - entry["utmos_teacher"], 3)
            summary["by_bucket"][b] = entry

    print(f"=== 4D AUDIO AUDIT ({args.label}, n={len(s_stats)}) ===")
    if "utmos_student" in summary:
        if "utmos_teacher" in summary:
            print(f"  UTMOS (1-5): Teacher={summary['utmos_teacher']:.3f} | Student={summary['utmos_student']:.3f} | Gap={summary['utmos_gap']:+.3f}")
        else:
            print(f"  UTMOS (1-5): Student={summary['utmos_student']:.3f}")
    for k in keys:
        if t_stats:
            print(f"  {k:20s}: Teacher={summary['teacher'][k]:8.4f} | Student={summary['student'][k]:8.4f} | Diff={summary['diff_student_minus_teacher'][k]:+8.4f}")
        else:
            print(f"  {k:20s}: Student={summary['student'][k]:8.4f}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
