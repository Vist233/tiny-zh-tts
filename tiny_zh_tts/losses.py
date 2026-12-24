"""
Losses and GAN discriminators for TinyZhTTS (Vocos / HiFi-GAN recipe).
Discriminators are ONLY used during training (0 bytes in exported <1MB model).
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiResolutionSTFTLoss(nn.Module):
    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (256, 512, 1024, 2048),
        hop_sizes: Tuple[int, ...] = (64, 128, 256, 512),
        win_lengths: Tuple[int, ...] = (256, 512, 1024, 2048),
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.hop_sizes = hop_sizes
        self.win_lengths = win_lengths

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: [B, T]
        min_len = min(pred.shape[-1], target.shape[-1])
        pred = pred[..., :min_len]
        target = target[..., :min_len]

        loss = 0.0
        for n_fft, hop, win in zip(self.fft_sizes, self.hop_sizes, self.win_lengths):
            window = torch.hann_window(win, device=pred.device, dtype=pred.dtype)
            sp = torch.stft(pred, n_fft, hop, win, window=window, return_complex=True)
            st = torch.stft(target, n_fft, hop, win, window=window, return_complex=True)
            mp = torch.sqrt(sp.real.pow(2) + sp.imag.pow(2) + 1e-7)
            mt = torch.sqrt(st.real.pow(2) + st.imag.pow(2) + 1e-7)

            # Spectral convergence + log magnitude L1
            sc = torch.norm(mt - mp, p="fro", dim=(-2, -1)) / (torch.norm(mt, p="fro", dim=(-2, -1)) + 1e-7)
            log_l1 = F.l1_loss(torch.log(mp + 1e-5), torch.log(mt + 1e-5))
            loss = loss + sc.mean() + log_l1
        return loss / len(self.fft_sizes)


class MelSpectrogramLoss(nn.Module):
    def __init__(self, sr: int = 24000, n_fft: int = 1024, hop_length: int = 256, n_mels: int = 80):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        # Build mel filterbank purely in torch (no torchaudio/librosa dependency)
        fb = self._build_mel_fb(sr, n_fft, n_mels, fmin=0.0, fmax=sr / 2.0)
        self.register_buffer("mel_fb", fb)

    @staticmethod
    def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
        return 2595.0 * torch.log10(1.0 + hz / 700.0)

    @staticmethod
    def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    @classmethod
    def _build_mel_fb(cls, sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float) -> torch.Tensor:
        n_freqs = n_fft // 2 + 1
        all_freqs = torch.linspace(0.0, sr / 2.0, n_freqs)
        m_min = cls._hz_to_mel(torch.tensor(fmin))
        m_max = cls._hz_to_mel(torch.tensor(fmax))
        m_pts = torch.linspace(m_min, m_max, n_mels + 2)
        f_pts = cls._mel_to_hz(m_pts)
        f_diff = f_pts[1:] - f_pts[:-1]
        slopes = f_pts.unsqueeze(0) - all_freqs.unsqueeze(1)
        down = -slopes[:, :-2] / (f_diff[:-1].unsqueeze(0) + 1e-8)
        up = slopes[:, 2:] / (f_diff[1:].unsqueeze(0) + 1e-8)
        fb = torch.clamp(torch.minimum(down, up), min=0.0)
        enorm = 2.0 / (f_pts[2 : n_mels + 2] - f_pts[:n_mels] + 1e-8)
        fb *= enorm.unsqueeze(0)
        return fb.T  # [n_mels, n_freqs]

    def mel(self, wav: torch.Tensor) -> torch.Tensor:
        window = torch.hann_window(self.n_fft, device=wav.device, dtype=wav.dtype)
        stft = torch.stft(wav, self.n_fft, self.hop_length, self.n_fft, window=window, return_complex=True)
        mag = torch.sqrt(stft.real.pow(2) + stft.imag.pow(2) + 1e-7)
        mel = torch.matmul(self.mel_fb.to(wav.dtype), mag)
        return torch.log(torch.clamp(mel, min=1e-5))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        min_len = min(pred.shape[-1], target.shape[-1])
        return F.l1_loss(self.mel(pred[..., :min_len]), self.mel(target[..., :min_len]))


class MultiScaleMelLoss(nn.Module):
    """Multi-scale Mel L1 loss (BigVGAN v2 / DAC recipe): sharpens both consonants and formants."""

    def __init__(self, sr: int = 24000):
        super().__init__()
        self.mels = nn.ModuleList(
            [
                MelSpectrogramLoss(sr=sr, n_fft=256, hop_length=64, n_mels=40),
                MelSpectrogramLoss(sr=sr, n_fft=512, hop_length=128, n_mels=64),
                MelSpectrogramLoss(sr=sr, n_fft=1024, hop_length=300, n_mels=80),
                MelSpectrogramLoss(sr=sr, n_fft=2048, hop_length=512, n_mels=128),
            ]
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return sum(m(pred, target) for m in self.mels) / len(self.mels)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        ch = [1, 16, 48, 96, 128, 128]
        self.convs = nn.ModuleList(
            [
                nn.utils.parametrizations.weight_norm(
                    nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3 if i < 4 else 1, 1), padding=(2, 0))
                )
                for i in range(5)
            ]
        )
        self.post = nn.utils.parametrizations.weight_norm(nn.Conv2d(128, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # x: [B, 1, T]
        B, C, T = x.shape
        if T % self.period != 0:
            n_pad = self.period - (T % self.period)
            x = F.pad(x, (0, n_pad), "reflect")
            T = T + n_pad
        x = x.view(B, C, T // self.period, self.period)
        fmap = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class ComplexSpecDiscriminator(nn.Module):
    """EnCodec / Vocos-style Complex STFT Discriminator (Real + Imag): directly hears phase/metallic buzz."""

    def __init__(self, n_fft: int, hop_length: int, win_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.convs = nn.ModuleList(
            [
                nn.utils.parametrizations.weight_norm(nn.Conv2d(2, 24, (3, 9), padding=(1, 4))),
                nn.utils.parametrizations.weight_norm(nn.Conv2d(24, 24, (3, 9), stride=(1, 2), padding=(1, 4))),
                nn.utils.parametrizations.weight_norm(nn.Conv2d(24, 24, (3, 9), stride=(1, 2), padding=(1, 4))),
                nn.utils.parametrizations.weight_norm(nn.Conv2d(24, 24, (3, 9), stride=(1, 2), padding=(1, 4))),
                nn.utils.parametrizations.weight_norm(nn.Conv2d(24, 24, (3, 3), padding=(1, 1))),
            ]
        )
        self.post = nn.utils.parametrizations.weight_norm(nn.Conv2d(24, 1, (3, 3), padding=(1, 1)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        # x: [B, 1, T]
        wav = x.squeeze(1)
        win = torch.hann_window(self.win_length, device=wav.device, dtype=wav.dtype)
        stft = torch.stft(wav, self.n_fft, self.hop_length, self.win_length, window=win, return_complex=True)
        h = torch.stack([stft.real, stft.imag], dim=1)  # [B, 2, F, T]
        fmap = []
        for conv in self.convs:
            h = F.leaky_relu(conv(h), 0.1)
            fmap.append(h)
        h = self.post(h)
        fmap.append(h)
        return h.flatten(1, -1), fmap


class CombinedDiscriminator(nn.Module):
    """V4: MPD (periods 2,3,5,7,11) + 5-scale Complex MS-STFTD (128..2048, Real+Imag)."""

    def __init__(self):
        super().__init__()
        self.mpd = nn.ModuleList([PeriodDiscriminator(p) for p in (2, 3, 5, 7, 11)])
        self.mrd = nn.ModuleList(
            [
                ComplexSpecDiscriminator(128, 32, 128),
                ComplexSpecDiscriminator(256, 64, 256),
                ComplexSpecDiscriminator(512, 128, 512),
                ComplexSpecDiscriminator(1024, 256, 1024),
                ComplexSpecDiscriminator(2048, 512, 2048),
            ]
        )

    def forward(self, real: torch.Tensor, fake: torch.Tensor):
        min_len = min(real.shape[-1], fake.shape[-1])
        real = real[..., :min_len].unsqueeze(1)
        fake = fake[..., :min_len].unsqueeze(1)
        real_outs, fake_outs, real_fmaps, fake_fmaps = [], [], [], []
        for d in list(self.mpd) + list(self.mrd):
            ro, rf = d(real)
            fo, ff = d(fake)
            real_outs.append(ro)
            fake_outs.append(fo)
            real_fmaps.append(rf)
            fake_fmaps.append(ff)
        return real_outs, fake_outs, real_fmaps, fake_fmaps


def discriminator_hinge_loss(real_outs: List[torch.Tensor], fake_outs: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for ro, fo in zip(real_outs, fake_outs):
        loss = loss + torch.mean(F.relu(1.0 - ro)) + torch.mean(F.relu(1.0 + fo))
    return loss / len(real_outs)


def generator_hinge_loss(fake_outs: List[torch.Tensor]) -> torch.Tensor:
    loss = 0.0
    for fo in fake_outs:
        loss = loss + torch.mean(F.relu(1.0 - fo))
    return loss / len(fake_outs)


def feature_matching_loss(
    real_fmaps: List[List[torch.Tensor]], fake_fmaps: List[List[torch.Tensor]]
) -> torch.Tensor:
    loss = 0.0
    count = 0
    for rf_list, ff_list in zip(real_fmaps, fake_fmaps):
        for rf, ff in zip(rf_list, ff_list):
            loss = loss + F.l1_loss(ff, rf.detach())
            count += 1
    return loss / max(count, 1)
