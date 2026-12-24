"""Zero-PyTorch standalone Chinese TTS inference using ONNX Runtime + NumPy Source-Filter iSTFT (v3)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Tuple

import numpy as np

from .frontend import ChineseFrontend


def numpy_stft(x: np.ndarray, n_fft: int = 1024, hop_length: int = 300, win_length: int = 1024) -> np.ndarray:
    """Exact NumPy equivalent of torch.stft(..., center=True, window=hann_window)."""
    pad = n_fft // 2
    x_pad = np.pad(x, (pad, pad), mode="reflect")
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length, dtype=np.float64) / win_length)).astype(np.float32)
    n_frames = 1 + (len(x_pad) - n_fft) // hop_length
    frames = np.lib.stride_tricks.as_strided(
        x_pad,
        shape=(n_frames, n_fft),
        strides=(hop_length * x_pad.strides[0], x_pad.strides[0]),
    )
    return np.fft.rfft(frames * win[None, :], n=n_fft, axis=1).T.astype(np.complex64)  # [n_bins, n_frames]


def numpy_istft_complex(
    spec: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 300,
    win_length: int = 1024,
) -> np.ndarray:
    """Exact NumPy equivalent of torch.istft(complex_spec, center=True, window=hann_window)."""
    n_frames = spec.shape[1]
    frames = np.fft.irfft(spec, n=n_fft, axis=0)
    win = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_length, dtype=np.float64) / win_length)).astype(np.float32)

    out_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros(out_len, dtype=np.float32)
    win_sq = np.zeros(out_len, dtype=np.float32)
    w2 = win * win

    for t in range(n_frames):
        s = t * hop_length
        y[s : s + win_length] += frames[:, t].astype(np.float32) * win
        win_sq[s : s + win_length] += w2

    pad = n_fft // 2
    y = y[pad : out_len - pad]
    win_sq = win_sq[pad : out_len - pad]
    mask = win_sq > 1e-8
    y[mask] /= win_sq[mask]
    return np.clip(y, -1.0, 1.0)


def numpy_source_filter_synth(
    h_harm_mag: np.ndarray,
    h_harm_phase: np.ndarray,
    h_noise_mag: np.ndarray,
    pred_log_f0: np.ndarray,
    pred_uv: np.ndarray,
    n_harmonics: int = 32,
    sr: int = 24000,
    n_fft: int = 1024,
    hop_length: int = 300,
    win_length: int = 1024,
    glottal_tilt: float = 0.75,
    noise_scale: float = 0.25,
) -> np.ndarray:
    """Zero-parameter physical glottal harmonic + noise excitation -> vocal-tract filter -> iSTFT."""
    T_fr = pred_log_f0.shape[0]
    T_wav = max((T_fr - 1) * hop_length, hop_length)

    lf0 = np.clip(pred_log_f0, 0.0, 6.5)
    uv = np.clip(pred_uv, 0.0, 1.0)
    f0_hz = np.clip(np.exp(lf0) - 1.0, 0.0, 650.0)

    x_old = np.linspace(0.0, 1.0, T_fr, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, T_wav, dtype=np.float64)
    f0_wav = np.interp(x_new, x_old, f0_hz).astype(np.float32)
    uv_wav = np.interp(x_new, x_old, uv).astype(np.float32)

    phase = np.cumsum((2.0 * math.pi / sr) * f0_wav, dtype=np.float64)
    nyq = 0.46 * sr
    harm_wav = np.zeros(T_wav, dtype=np.float32)
    for k in range(1, n_harmonics + 1):
        mask_k = (f0_wav * k < nyq).astype(np.float32)
        amp_k = 1.0 / (float(k) ** glottal_tilt)
        harm_wav += (amp_k * mask_k) * np.sin(phase * float(k)).astype(np.float32)

    harm_wav *= uv_wav / math.sqrt(float(n_harmonics))
    rng = np.random.default_rng(1234)
    noise_wav = rng.standard_normal(T_wav).astype(np.float32) * noise_scale

    s_harm = numpy_stft(harm_wav, n_fft, hop_length, win_length)[:, :T_fr]
    s_noise = numpy_stft(noise_wav, n_fft, hop_length, win_length)[:, :T_fr]

    h_harm = h_harm_mag * (np.cos(h_harm_phase) + 1j * np.sin(h_harm_phase))
    s_out = h_harm * s_harm + h_noise_mag * s_noise
    return numpy_istft_complex(s_out, n_fft=n_fft, hop_length=hop_length, win_length=win_length)


def numpy_length_regulate(h: np.ndarray, durs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    C = h.shape[1]
    d_int = np.maximum(np.rint(durs[0]).astype(np.int64), 0)
    total = max(int(d_int.sum()), 1)
    expanded = np.zeros((1, C, total), dtype=np.float32)
    pos_feat = np.zeros((1, 2, total), dtype=np.float32)
    cur = 0
    for i, d in enumerate(d_int):
        if d <= 0:
            continue
        expanded[0, :, cur : cur + d] = h[0, :, i : i + 1]
        if d == 1:
            pos_feat[0, 0, cur] = 0.5
        else:
            pos_feat[0, 0, cur : cur + d] = np.linspace(0.0, 1.0, d, dtype=np.float32)
        pos_feat[0, 1, cur : cur + d] = math.log1p(int(d)) / 4.0
        cur += d
    return expanded, pos_feat


class TinyZhTTSOnnx:
    def __init__(self, model_dir: str | Path, use_int8: bool = True, threads: int = 1):
        import onnxruntime as ort

        model_dir = Path(model_dir)
        with open(model_dir / "config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        lex = model_dir / "zh_lexicon.json"
        self.frontend = ChineseFrontend(str(lex) if lex.is_file() else None)

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1

        suffix = "int8" if use_int8 else "fp32"
        self.enc = ort.InferenceSession(str(model_dir / f"encoder_{suffix}.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(model_dir / f"decoder_{suffix}.onnx"), sess_options=opts, providers=["CPUExecutionProvider"])

    def synth_ids(self, ph_ids: list[int], speed: float = 1.0) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        ph = np.array([ph_ids], dtype=np.int64)
        h, log_dur = self.enc.run(None, {"ph_ids": ph})
        dur = np.clip(np.rint((np.exp(log_dur) - 1.0) / max(speed, 0.25)), 1.0, 80.0)
        expanded, pos_feat = numpy_length_regulate(h, dur)
        hm, hp, nm, lf0, uv = self.dec.run(None, {"expanded": expanded, "pos_feat": pos_feat})
        wav = numpy_source_filter_synth(
            hm[0], hp[0], nm[0], lf0[0], uv[0],
            n_harmonics=self.cfg.get("n_harmonics", 32),
            sr=self.cfg["sr"],
            n_fft=self.cfg["n_fft"],
            hop_length=self.cfg["hop_length"],
            win_length=self.cfg["win_length"],
            glottal_tilt=self.cfg.get("glottal_tilt", 0.5),
            noise_scale=self.cfg.get("noise_scale", 0.1),
        )
        return wav, time.perf_counter() - t0

    def synth(self, text: str, speed: float = 1.0) -> Tuple[np.ndarray, float]:
        return self.synth_ids(self.frontend.text_to_ids(text), speed=speed)
