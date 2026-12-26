"""Zero-PyTorch standalone Chinese TTS inference using ONNX Runtime + NumPy iSTFT (v6 Pure Vocos)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Tuple

import numpy as np

from .frontend import ChineseFrontend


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

        mag, phase, _, _ = self.dec.run(
            None,
            {"expanded": expanded, "pos_feat": pos_feat},
        )
        spec = mag[0] * (np.cos(phase[0]) + 1j * np.sin(phase[0]))
        wav = numpy_istft_complex(
            spec,
            n_fft=int(self.cfg.get("istft_n_fft", 1024)),
            hop_length=int(self.cfg.get("istft_hop", 300)),
            win_length=int(self.cfg.get("istft_win", 1024)),
        )
        return wav, time.perf_counter() - t0

    def synth(self, text: str, speed: float = 1.0) -> Tuple[np.ndarray, float]:
        return self.synth_ids(self.frontend.text_to_ids(text), speed=speed)
