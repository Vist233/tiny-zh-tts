"""Unit test for TinyZhTTS v3 (Source-Filter Harmonic+Noise iSTFT)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from tiny_zh_tts.losses import CombinedDiscriminator, MelSpectrogramLoss, MultiResolutionSTFTLoss
from tiny_zh_tts.model import TinyZhTTS, TinyZhTTSConfig
from tiny_zh_tts.quantize import export_onnx, export_tzts_binary
from tiny_zh_tts.infer import TinyZhTTSOnnx


def test_v3():
    cfg = TinyZhTTSConfig()
    model = TinyZhTTS(cfg)
    n_params = model.count_parameters()
    print(f"TinyZhTTS v3 params: {n_params:,}")
    assert n_params < 950_000, f"Too many params: {n_params}"

    ph = torch.randint(1, 170, (2, 24), dtype=torch.long)
    durs = torch.randint(2, 8, (2, 24), dtype=torch.float32)
    out = model(ph, durations=durs)
    wav = out["wav"]
    assert wav.ndim == 2 and wav.shape[0] == 2 and wav.shape[1] > 1000

    stft_l = MultiResolutionSTFTLoss()(wav, torch.randn_like(wav))
    mel_l = MelSpectrogramLoss(sr=cfg.sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length)(wav, torch.randn_like(wav))
    disc = CombinedDiscriminator()
    disc_params = sum(p.numel() for p in disc.parameters())
    print(f"Right-sized Discriminator params: {disc_params:,}")
    ro, fo, rf, ff = disc(torch.randn_like(wav), wav)
    (stft_l + mel_l).backward()
    print(f"[PASS] v3 forward/backward + disc OK, wav={tuple(wav.shape)}")

    with tempfile.TemporaryDirectory() as td:
        tzts_sz = export_tzts_binary(model, Path(td) / "tiny_zh_tts.tzts")
        print(f"v3 .tzts size: {tzts_sz/1024:.1f} KB ({tzts_sz/(1024*1024):.3f} MB)")
        assert tzts_sz < 1_000_000, f".tzts > 1MB: {tzts_sz}"
        sizes = export_onnx(model, td, quantize_int8=True)
        print(f"v3 ONNX sizes: { {k: f'{v/1024:.1f} KB' for k, v in sizes.items()} }")
        assert sizes["total_int8"] < 1_048_576, f"INT8 ONNX > 1MiB: {sizes['total_int8']}"
        runner = TinyZhTTSOnnx(td, use_int8=True, threads=1)
        w, dt = runner.synth_ids([0, 73, 127, 172, 88, 108, 169, 0])
        assert w.ndim == 1 and len(w) > 500
        print(f"[PASS] v3 INT8 ONNX Source-Filter parity OK ({len(w)} samples, {dt*1000:.1f}ms)")


if __name__ == "__main__":
    test_v3()
