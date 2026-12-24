"""
TinyZhTTS v3: Sub-1MB Natural Mandarin Chinese TTS (~800K parameters).

Key upgrade over v2 (eliminates metallic/robotic voice):
- True Time-Domain Source-Filter Vocoder (same physical principle as mesm-tts / NSF-HiFiGAN):
  1. Predicts frame-level F0 + UV (voicing) from exact 0-ms Kokoro-aligned representations
  2. Synthesizes an anti-aliased 32-harmonic glottal sine bank + Gaussian noise at 24 kHz
  3. Transforms both sources via STFT (giving physically phase-coherent harmonics & natural noise)
  4. Tiny ConvNeXt vocal-tract filter predicts smooth (H_harm_mag, H_harm_phase, H_noise_mag)
  5. Single-pass iSTFT(H_harm * S_harm + H_noise * S_noise) -> warm, natural 24 kHz speech!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TinyZhTTSConfig:
    vocab_size: int = 178
    sr: int = 24000
    n_fft: int = 1024
    hop_length: int = 300     # 1 Kokoro dur unit (600 samples) == EXACTLY 2 frames
    win_length: int = 1024

    enc_dim: int = 96
    enc_layers: int = 4
    enc_kernel: int = 7
    enc_exp: int = 2

    frame_dim: int = 96
    frame_layers: int = 4
    frame_kernel: int = 7
    frame_exp: int = 2

    dec_dim: int = 112
    dec_layers: int = 5
    dec_kernel: int = 7
    dec_exp: int = 2

    n_harmonics: int = 32
    use_snake: bool = True
    glottal_tilt: float = 0.75
    noise_scale: float = 0.25
    dropout: float = 0.05


class ConvNeXt1dBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        expansion: int = 2,
        dropout: float = 0.0,
        use_snake: bool = False,
    ):
        super().__init__()
        pad = kernel_size // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        hidden = dim * expansion
        self.pwconv1 = nn.Linear(dim, hidden)
        self.use_snake = use_snake
        if use_snake:
            self.snake_alpha = nn.Parameter(torch.ones(hidden))
        self.pwconv2 = nn.Linear(hidden, dim)
        self.gamma = nn.Parameter(torch.full((dim,), 1e-2))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        if self.use_snake:
            a = self.snake_alpha.abs() + 1e-4
            s = torch.sin(a * x)
            x = x + (s * s) / a
        else:
            x = F.gelu(x)
        x = self.drop(x)
        x = self.pwconv2(x)
        x = x * self.gamma
        x = x.transpose(1, 2)
        return residual + x


class DurationPredictor(nn.Module):
    def __init__(self, dim: int, hidden: int = 96, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(dim, hidden, kernel_size, padding=pad)
        self.norm1 = nn.LayerNorm(hidden, eps=1e-5)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size, padding=pad)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-5)
        self.proj = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x).transpose(1, 2))).transpose(1, 2)
        h = F.gelu(self.norm2(self.conv2(h).transpose(1, 2)))
        return self.proj(h).squeeze(-1)


def length_regulate(
    x: torch.Tensor,
    durations: torch.Tensor,
    max_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fully vectorized GPU length regulator (ZERO .item() syncs per token)."""
    B, C, T_ph = x.shape
    device = x.device
    durs = torch.clamp(durations.long(), min=0)
    cum = torch.cumsum(durs, dim=1).contiguous()
    starts = cum - durs
    lengths = cum[:, -1]
    T_max = int(lengths.max().item()) if max_len is None else int(max_len)
    T_max = max(T_max, 1)

    fr = torch.arange(T_max, device=device).unsqueeze(0).expand(B, T_max).contiguous()
    frame_mask = fr < lengths.unsqueeze(1)

    ph_idx = torch.searchsorted(cum, fr, right=True).clamp(max=T_ph - 1)
    idx_exp = ph_idx.unsqueeze(1).expand(B, C, T_max)
    expanded = torch.gather(x, 2, idx_exp) * frame_mask.unsqueeze(1).to(x.dtype)

    fr_start = torch.gather(starts, 1, ph_idx)
    fr_dur = torch.gather(durs, 1, ph_idx).clamp(min=1)
    rel_pos = torch.where(
        fr_dur > 1,
        (fr - fr_start).float() / (fr_dur - 1).float().clamp(min=1.0),
        torch.full_like(fr, 0.5, dtype=torch.float32),
    ).clamp(0.0, 1.0)
    log_d = torch.log1p(fr_dur.float()) / 4.0

    pos_feat = torch.stack([rel_pos, log_d], dim=1) * frame_mask.unsqueeze(1).float()
    return expanded, pos_feat, frame_mask


def synthesize_source_stft(
    log_f0: torch.Tensor,
    uv_prob: torch.Tensor,
    window: torch.Tensor,
    n_harmonics: int = 32,
    sr: int = 24000,
    n_fft: int = 1024,
    hop_length: int = 300,
    win_length: int = 1024,
    random_phase: bool = False,
    glottal_tilt: float = 0.75,
    noise_scale: float = 0.25,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Zero-parameter physical glottal harmonic + noise excitation -> complex STFT.
    V4 upgrades: warmer Rosenberg-like glottal roll-off (1/k^0.75), subtle training F0 micro-jitter,
    and higher noise headroom (0.25) for natural voiced breathiness & frication.
    """
    B, T_fr = log_f0.shape
    device = log_f0.device
    T_wav = max((T_fr - 1) * hop_length, hop_length)

    lf0 = torch.clamp(log_f0.detach(), min=0.0, max=6.5)
    uv = uv_prob.detach().clamp(0.0, 1.0)
    f0_hz = torch.clamp(torch.exp(lf0) - 1.0, min=0.0, max=650.0)
    if random_phase:
        # Subtle organic vocal-fold micro-jitter (~0.25%) prevents rigid mechanical comb overfitting
        f0_hz = f0_hz * (1.0 + 0.0025 * torch.randn_like(f0_hz))

    # Upsample F0 and UV smoothly to 24 kHz audio rate
    f0_wav = F.interpolate(f0_hz.unsqueeze(1), size=T_wav, mode="linear", align_corners=False).squeeze(1)
    uv_wav = F.interpolate(uv.unsqueeze(1), size=T_wav, mode="linear", align_corners=False).squeeze(1)

    # Continuous instantaneous phase in radians (exact integration)
    dphase = (2.0 * math.pi / sr) * f0_wav  # [B, T_wav]
    phase = torch.cumsum(dphase, dim=1)     # [B, T_wav]
    if random_phase:
        phase = phase + torch.rand((B, 1), device=device) * (2.0 * math.pi)

    # Sum anti-aliased harmonics up to 0.92 * Nyquist (zero aliasing buzz!)
    nyquist_lim = 0.46 * sr
    harm_wav = torch.zeros((B, T_wav), device=device, dtype=torch.float32)
    for k in range(1, n_harmonics + 1):
        mask_k = (f0_wav * k < nyquist_lim).float()
        amp_k = 1.0 / (float(k) ** glottal_tilt)
        harm_wav = harm_wav + (amp_k * mask_k) * torch.sin(phase * float(k))

    harm_wav = harm_wav * (uv_wav / math.sqrt(float(n_harmonics)))
    noise_wav = torch.randn((B, T_wav), device=device, dtype=torch.float32) * noise_scale

    s_harm = torch.stft(harm_wav, n_fft, hop_length, win_length, window=window, center=True, return_complex=True)
    s_noise = torch.stft(noise_wav, n_fft, hop_length, win_length, window=window, center=True, return_complex=True)
    # Match exact T_fr
    s_harm = s_harm[:, :, :T_fr]
    s_noise = s_noise[:, :, :T_fr]
    return s_harm, s_noise


class TinyZhTTS(nn.Module):
    def __init__(self, cfg: TinyZhTTSConfig):
        super().__init__()
        self.cfg = cfg

        self.ph_emb = nn.Embedding(cfg.vocab_size, cfg.enc_dim)
        self.encoder = nn.Sequential(
            *[
                ConvNeXt1dBlock(cfg.enc_dim, cfg.enc_kernel, cfg.enc_exp, cfg.dropout)
                for _ in range(cfg.enc_layers)
            ]
        )
        self.dur_pred = DurationPredictor(cfg.enc_dim, hidden=cfg.enc_dim)

        self.frame_in = nn.Conv1d(cfg.enc_dim + 2, cfg.frame_dim, kernel_size=1)
        self.frame_trunk = nn.Sequential(
            *[
                ConvNeXt1dBlock(cfg.frame_dim, cfg.frame_kernel, cfg.frame_exp, cfg.dropout)
                for _ in range(cfg.frame_layers)
            ]
        )
        self.f0_head = nn.Conv1d(cfg.frame_dim, 2, kernel_size=3, padding=1)

        # Vocal-tract filter decoder conditioned on frame hidden + (log_f0, uv)
        self.dec_in = nn.Conv1d(cfg.frame_dim + 2, cfg.dec_dim, kernel_size=1)
        self.decoder = nn.Sequential(
            *[
                ConvNeXt1dBlock(
                    cfg.dec_dim,
                    cfg.dec_kernel,
                    cfg.dec_exp,
                    cfg.dropout,
                    use_snake=cfg.use_snake,
                )
                for _ in range(cfg.dec_layers)
            ]
        )
        self.dec_norm = nn.LayerNorm(cfg.dec_dim, eps=1e-5)
        # Predicts per-bin: [log_H_harm_mag (513), H_harm_phase (513), log_H_noise_mag (513)]
        n_bins = cfg.n_fft // 2 + 1
        self.filter_head = nn.Linear(cfg.dec_dim, n_bins * 3)
        self.register_buffer("window", torch.hann_window(cfg.win_length), persistent=False)

    def encode_text(self, ph_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.ph_emb(ph_ids).transpose(1, 2)
        h = self.encoder(x)
        log_dur = self.dur_pred(h)
        return h, log_dur

    def predict_filter(
        self,
        expanded: torch.Tensor,
        pos_feat: torch.Tensor,
        gt_log_f0: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.frame_in(torch.cat([expanded, pos_feat], dim=1))
        h = self.frame_trunk(h)

        f0_uv = self.f0_head(h)
        pred_log_f0 = f0_uv[:, 0, :]
        pred_uv_logits = f0_uv[:, 1, :]
        pred_uv = torch.sigmoid(pred_uv_logits)

        use_f0 = gt_log_f0 if gt_log_f0 is not None else pred_log_f0
        use_uv = gt_uv if gt_uv is not None else pred_uv

        f0_feat = torch.stack([torch.clamp(use_f0.detach(), 0.0, 6.5) / 6.0, use_uv.detach()], dim=1)
        d = self.dec_in(torch.cat([h, f0_feat], dim=1))
        d = self.decoder(d)
        d = self.dec_norm(d.transpose(1, 2))
        filt = self.filter_head(d).transpose(1, 2)  # [B, 3*n_bins, T_fr]

        n_bins = self.cfg.n_fft // 2 + 1
        h_harm_mag = torch.exp(torch.clamp(filt[:, :n_bins, :], min=-10.0, max=6.0))
        h_harm_phase = math.pi * torch.tanh(filt[:, n_bins : 2 * n_bins, :])
        h_noise_mag = torch.exp(torch.clamp(filt[:, 2 * n_bins :, :], min=-10.0, max=6.0))
        return h_harm_mag, h_harm_phase, h_noise_mag, pred_log_f0, pred_uv_logits, pred_uv

    def decode_frames(
        self,
        expanded: torch.Tensor,
        pos_feat: torch.Tensor,
        gt_log_f0: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        h_harm_mag, h_harm_phase, h_noise_mag, pred_log_f0, pred_uv_logits, pred_uv = self.predict_filter(
            expanded, pos_feat, gt_log_f0=gt_log_f0, gt_uv=gt_uv
        )
        use_f0 = gt_log_f0 if gt_log_f0 is not None else pred_log_f0
        use_uv = gt_uv if gt_uv is not None else pred_uv

        s_harm, s_noise = synthesize_source_stft(
            use_f0, use_uv, self.window,
            n_harmonics=self.cfg.n_harmonics,
            sr=self.cfg.sr,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length,
            random_phase=self.training,
            glottal_tilt=self.cfg.glottal_tilt,
            noise_scale=self.cfg.noise_scale,
        )

        # Apply smooth vocal-tract transfer function to physically coherent harmonic & noise sources
        h_harm_complex = torch.complex(
            h_harm_mag * torch.cos(h_harm_phase),
            h_harm_mag * torch.sin(h_harm_phase),
        )
        s_out = h_harm_complex * s_harm + h_noise_mag * s_noise

        wav = torch.istft(
            s_out,
            n_fft=self.cfg.n_fft,
            hop_length=self.cfg.hop_length,
            win_length=self.cfg.win_length,
            window=self.window,
            center=True,
        )
        return {
            "wav": wav,
            "pred_log_f0": pred_log_f0,
            "pred_uv_logits": pred_uv_logits,
            "pred_uv": pred_uv,
        }

    def forward(
        self,
        ph_ids: torch.Tensor,
        durations: Optional[torch.Tensor] = None,
        speed: float = 1.0,
        gt_log_f0: Optional[torch.Tensor] = None,
        gt_uv: Optional[torch.Tensor] = None,
        max_frames: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        h, pred_log_dur = self.encode_text(ph_ids)
        if durations is None:
            dur = torch.round((torch.exp(pred_log_dur) - 1.0) / max(speed, 0.25))
            dur = torch.clamp(dur, min=1.0, max=80.0)
        else:
            dur = durations

        expanded, pos_feat, frame_mask = length_regulate(h, dur, max_len=max_frames)
        out = self.decode_frames(expanded, pos_feat, gt_log_f0=gt_log_f0, gt_uv=gt_uv)
        out["pred_log_dur"] = pred_log_dur
        out["durations"] = dur
        out["frame_mask"] = frame_mask
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
