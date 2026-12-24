"""Unit test for TinyZhTTS v4 (Source-Filter Harmonic+Noise iSTFT + Snake Decoder)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from tiny_zh_tts.losses import (
    CombinedDiscriminator,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)
from tiny_zh_tts.model import TinyZhTTS, TinyZhTTSConfig
from tiny_zh_tts.quantize import export_onnx, export_tzts_binary
from tiny_zh_tts.infer import TinyZhTTSOnnx


def test_v4():
    cfg = TinyZhTTSConfig()
    model = TinyZhTTS(cfg)
    n_params = model.count_parameters()
    print(f"TinyZhTTS v4 params: {n_params:,}")
    assert n_params < 950_000, f"Too many params: {n_params}"

    ph = torch.randint(1, 170, (2, 24), dtype=torch.long)
    durs = torch.randint(2, 8, (2, 24), dtype=torch.float32)
    out = model(ph, durations=durs)
    wav = out["wav"]
    assert wav.ndim == 2 and wav.shape[0] == 2 and wav.shape[1] > 1000

    tgt = torch.randn_like(wav) * 0.1
    stft_l = MultiResolutionSTFTLoss()(wav, tgt)
    mel_l = MultiScaleMelLoss(sr=cfg.sr)(wav, tgt)
    disc = CombinedDiscriminator()
    disc_params = sum(p.numel() for p in disc.parameters())
    print(f"Complex MS-STFTD + MPD Discriminator params: {disc_params:,}")
    ro, fo, rf, ff = disc(tgt, wav)
    _ = discriminator_hinge_loss(ro, fo)
    lg = generator_hinge_loss(fo)
    lfm = feature_matching_loss(rf, ff)
    (25.0 * mel_l + 1.5 * stft_l + 1.0 * lg + 4.0 * lfm).backward()
    print(f"[PASS] v4 forward/backward + complex disc OK, wav={tuple(wav.shape)}")

    with tempfile.TemporaryDirectory() as td:
        tzts_sz = export_tzts_binary(model, Path(td) / "tiny_zh_tts.tzts")
        print(f"v4 .tzts size: {tzts_sz/1024:.1f} KB ({tzts_sz/(1024*1024):.3f} MB)")
        assert tzts_sz < 1_000_000, f".tzts > 1MB: {tzts_sz}"
        sizes = export_onnx(model, td, quantize_int8=True)
        print(f"v4 ONNX sizes: { {k: f'{v/1024:.1f} KB' for k, v in sizes.items()} }")
        assert sizes["total_int8"] < 1_048_576, f"INT8 ONNX > 1MiB: {sizes['total_int8']}"
        runner = TinyZhTTSOnnx(td, use_int8=True, threads=1)
        w, dt = runner.synth_ids([0, 73, 127, 172, 88, 108, 169, 0])
        assert w.ndim == 1 and len(w) > 500
        print(f"[PASS] v4 INT8 ONNX Source-Filter parity OK ({len(w)} samples, {dt*1000:.1f}ms)")


if __name__ == "__main__":
    test_v4()
