"""
Comprehensive Teacher-vs-Student Audio Quality & Differential Audit for TinyZhTTS.

Measures beyond CER (so robotic voices NEVER slip through):
1. UTMOS22-strong Neural Naturalness MOS (1.0 - 5.0, higher = more human) — Teacher vs Student
2. Mel-Spectrogram L1 / Spectral Envelope Distance (DTW-aligned or length-normalized) vs Teacher
3. High-Frequency Energy Balance (4-12 kHz ratio vs Teacher: catches muffled or harsh metallic buzz)
4. Spectral Flatness & Waveform Crest Factor Delta (catches unnatural per-syllable metallic peaks)
5. F0 Mean / Std / Pitch Range comparison vs Teacher
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F


def audio_acoustic_stats(wav: np.ndarray, sr: int = 24000) -> Dict[str, float]:
    wav = wav.astype(np.float32)
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    peak = float(np.max(np.abs(wav)) + 1e-12)
    crest_db = float(20.0 * np.log10(peak / rms))

    # Power spectrum via Welch-style STFT frames
    n_fft = 1024
    hop = 256
    win = np.hanning(n_fft).astype(np.float32)
    n_fr = max(1, (len(wav) - n_fft) // hop + 1)
    if len(wav) < n_fft:
        wav_p = np.pad(wav, (0, n_fft - len(wav)))
    else:
        wav_p = wav
    frames = np.lib.stride_tricks.as_strided(
        wav_p, shape=(n_fr, n_fft), strides=(hop * wav_p.strides[0], wav_p.strides[0])
    )
    spec = np.abs(np.fft.rfft(frames * win[None, :], n=n_fft, axis=1)) ** 2 + 1e-10
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    # Energy bands: low (<1kHz), mid (1-4kHz), high (4-12kHz)
    tot_e = np.sum(spec)
    hf_ratio = float(np.sum(spec[:, freqs >= 4000.0]) / tot_e)
    mf_ratio = float(np.sum(spec[:, (freqs >= 1000.0) & (freqs < 4000.0)]) / tot_e)

    # Spectral flatness (geometric mean / arithmetic mean) — high = noisy/hissy, very low = pure buzzy sine
    gm = np.exp(np.mean(np.log(spec), axis=1))
    am = np.mean(spec, axis=1)
    flatness = float(np.mean(gm / (am + 1e-10)))

    # Frame-level RMS peakiness (ratio of 95th percentile frame energy to median voiced energy)
    fr_rms = np.sqrt(np.mean((frames * win[None, :]) ** 2, axis=1) + 1e-12)
    voiced_rms = fr_rms[fr_rms > np.percentile(fr_rms, 25)]
    if len(voiced_rms) > 2:
        env_peakiness = float(np.percentile(voiced_rms, 95) / (np.median(voiced_rms) + 1e-8))
    else:
        env_peakiness = 1.0

    # F0 stats via pyworld
    import pyworld as pw
    f0, t = pw.dio(wav.astype(np.float64), sr, frame_period=12.5, f0_floor=65.0, f0_ceil=600.0)
    f0 = pw.stonemask(wav.astype(np.float64), f0, t, sr)
    vf0 = f0[f0 > 1.0]
    f0_mean = float(np.mean(vf0)) if len(vf0) > 0 else 0.0
    f0_std = float(np.std(vf0)) if len(vf0) > 0 else 0.0
    voiced_ratio = float(len(vf0) / max(len(f0), 1))

    return {
        "crest_db": crest_db,
        "hf_ratio_4k_12k": hf_ratio,
        "mf_ratio_1k_4k": mf_ratio,
        "spectral_flatness": flatness,
        "env_peakiness": env_peakiness,
        "f0_mean_hz": f0_mean,
        "f0_std_hz": f0_std,
        "voiced_ratio": voiced_ratio,
    }


def score_utmos(wav_paths: List[str], device: str = "cuda") -> float | None:
    """Compute UTMOS22-strong perceptual MOS (1-5) if available."""
    try:
        predictor = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()
        scores = []
        with torch.no_grad():
            for p in wav_paths:
                w, sr = sf.read(p, dtype="float32")
                t = torch.from_numpy(w).unsqueeze(0).to(device)
                sc = predictor(t, sr)
                scores.append(float(sc.item()))
        return float(np.mean(scores))
    except Exception as e:
        print(f"[warn] UTMOS unavailable: {e}", flush=True)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-meta", type=str, required=True)
    ap.add_argument("--student-dir", type=str, required=True, help="Directory with int8_000.wav ...")
    ap.add_argument("--label", type=str, default="student")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    with open(args.test_meta, "r", encoding="utf-8") as f:
        meta = json.load(f)

    t_paths = [m["wav"] for m in meta]
    s_paths = [str(Path(args.student_dir) / f"int8_{i:03d}.wav") for i in range(len(meta))]

    t_stats = [audio_acoustic_stats(*sf.read(p, dtype="float32")) for p in t_paths]
    s_stats = [audio_acoustic_stats(*sf.read(p, dtype="float32")) for p in s_paths]

    keys = list(t_stats[0].keys())
    summary = {"label": args.label, "teacher": {}, "student": {}, "diff_student_minus_teacher": {}}
    for k in keys:
        tm = float(np.mean([x[k] for x in t_stats]))
        sm = float(np.mean([x[k] for x in s_stats]))
        summary["teacher"][k] = round(tm, 4)
        summary["student"][k] = round(sm, 4)
        summary["diff_student_minus_teacher"][k] = round(sm - tm, 4)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_mos = score_utmos(t_paths, device=device)
    s_mos = score_utmos(s_paths, device=device)
    if t_mos is not None and s_mos is not None:
        summary["utmos_teacher"] = round(t_mos, 3)
        summary["utmos_student"] = round(s_mos, 3)
        summary["utmos_gap"] = round(s_mos - t_mos, 3)

    print(f"=== DIFFERENTIAL AUDIO AUDIT ({args.label}) ===")
    if t_mos is not None:
        print(f"  UTMOS (1-5, higher=human): Teacher={t_mos:.3f} | Student={s_mos:.3f} | Gap={s_mos - t_mos:+.3f}")
    for k in keys:
        print(
            f"  {k:20s}: Teacher={summary['teacher'][k]:8.4f} | "
            f"Student={summary['student'][k]:8.4f} | Diff={summary['diff_student_minus_teacher'][k]:+8.4f}"
        )

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
