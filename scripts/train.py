"""
2-Stage Training for TinyZhTTS v2 (0-ms exact Kokoro alignment, hop_length=300).
- Stage 1: MR-STFT + 80-bin Mel L1 + LogDur L1 + LogF0 L1 + UV BCE
- Stage 2: BF16 MPD+MRD GAN Polish (Hinge GAN + Feature Matching)
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tiny_zh_tts.frontend import ChineseFrontend
from tiny_zh_tts.losses import (
    CombinedDiscriminator,
    MelSpectrogramLoss,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)
from tiny_zh_tts.model import TinyZhTTS, TinyZhTTSConfig, length_regulate


class ShardDataset(Dataset):
    def __init__(self, shard_paths: List[str]):
        self.items = []
        for sp in sorted(shard_paths):
            self.items.extend(torch.load(sp, weights_only=False))
        print(f"Loaded {len(self.items)} utterances from {len(shard_paths)} shards.", flush=True)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        it = self.items[idx]
        return {
            "ph_ids": it["ph_ids"].long(),
            "durations": it["durations"].float(),
            "log_f0": it["log_f0"].float(),
            "uv": it["uv"].float(),
            "wav": it["wav_i16"].float() / 32768.0,
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    B = len(batch)
    max_ph = max(x["ph_ids"].shape[0] for x in batch)
    max_fr = max(x["log_f0"].shape[0] for x in batch)
    max_wav = max(x["wav"].shape[0] for x in batch)

    ph_ids = torch.zeros((B, max_ph), dtype=torch.long)
    durations = torch.zeros((B, max_ph), dtype=torch.float32)
    ph_mask = torch.zeros((B, max_ph), dtype=torch.bool)
    log_f0 = torch.zeros((B, max_fr), dtype=torch.float32)
    uv = torch.zeros((B, max_fr), dtype=torch.float32)
    fr_mask = torch.zeros((B, max_fr), dtype=torch.bool)
    wav = torch.zeros((B, max_wav), dtype=torch.float32)

    for i, x in enumerate(batch):
        tp, tf, tw = x["ph_ids"].shape[0], x["log_f0"].shape[0], x["wav"].shape[0]
        ph_ids[i, :tp] = x["ph_ids"]
        durations[i, :tp] = x["durations"]
        ph_mask[i, :tp] = True
        log_f0[i, :tf] = x["log_f0"]
        uv[i, :tf] = x["uv"]
        fr_mask[i, :tf] = True
        wav[i, :tw] = x["wav"]

    return {
        "ph_ids": ph_ids,
        "durations": durations,
        "ph_mask": ph_mask,
        "log_f0": log_f0,
        "uv": uv,
        "fr_mask": fr_mask,
        "wav": wav,
    }


def slice_frames_and_wav(
    expanded: torch.Tensor,
    pos_feat: torch.Tensor,
    log_f0: torch.Tensor,
    uv: torch.Tensor,
    wav: torch.Tensor,
    fr_mask: torch.Tensor,
    seg_frames: int = 128,
    hop_length: int = 300,
):
    B, C, T_fr = expanded.shape
    device = expanded.device
    seg_wav = (seg_frames - 1) * hop_length

    valid_lens = fr_mask.sum(dim=1).clamp(min=1)
    max_start = (valid_lens - seg_frames).clamp(min=0)
    starts = (torch.rand(B, device=device) * (max_start + 1).float()).long()

    f_idx = (starts.unsqueeze(1) + torch.arange(seg_frames, device=device).unsqueeze(0)).clamp(max=T_fr - 1)
    exp_s = torch.gather(expanded, 2, f_idx.unsqueeze(1).expand(B, C, seg_frames))
    pos_s = torch.gather(pos_feat, 2, f_idx.unsqueeze(1).expand(B, 2, seg_frames))
    f0_s = torch.gather(log_f0, 1, f_idx)
    uv_s = torch.gather(uv, 1, f_idx)

    w_starts = starts * hop_length
    w_idx = (w_starts.unsqueeze(1) + torch.arange(seg_wav, device=device).unsqueeze(0)).clamp(max=wav.shape[1] - 1)
    wav_s = torch.gather(wav, 1, w_idx)
    return exp_s, pos_s, f0_s, uv_s, wav_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, default="/root/zh_tts_data_v2")
    ap.add_argument("--out-dir", type=str, default="/root/zh_tts_ckpt_v2")
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--gan-batch-size", type=int, default=24)
    ap.add_argument("--stage1-epochs", type=int, default=100)
    ap.add_argument("--stage2-epochs", type=int, default=70)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(glob.glob(os.path.join(args.data_dir, "shard_*.pt")))
    assert len(shards) >= 1, f"No shards in {args.data_dir}"
    ds = ShardDataset(shards)
    n_val = max(32, min(200, len(ds) // 50))
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(42)
    )

    loader_s1 = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, drop_last=True)
    loader_s2 = DataLoader(train_ds, batch_size=args.gan_batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    cfg = TinyZhTTSConfig()
    model = TinyZhTTS(cfg).to(device)
    disc = CombinedDiscriminator().to(device)
    disc_params = sum(p.numel() for p in disc.parameters())
    print(f"TinyZhTTS v5 (NSF-iSTFTNet) params: G={model.count_parameters():,} | D={disc_params:,}", flush=True)

    start_epoch = 1
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        print(f"Resumed from {args.resume} -> ep {start_epoch}", flush=True)

    mr_stft = MultiResolutionSTFTLoss().to(device)
    multi_mel_fn = MultiScaleMelLoss(sr=cfg.sr).to(device)
    mel_loss_fn = MelSpectrogramLoss(sr=cfg.sr, n_fft=1024, hop_length=cfg.hop_length).to(device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=min(args.lr * 0.35, 2.0e-4), betas=(0.8, 0.99), weight_decay=1e-4)

    total_epochs = args.stage1_epochs + args.stage2_epochs
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=total_epochs, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(args.stage2_epochs, 1), eta_min=1e-5)

    best_val_mel = 999.0
    best_s2_mel = 999.0
    last_d_ema = 1.5
    t0 = time.time()

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        use_gan = epoch > args.stage1_epochs
        loader = loader_s2 if use_gan else loader_s1
        tf_prob = max(0.0, 1.0 - epoch / max(1, int(args.stage1_epochs * 0.40)))

        ep_mel, ep_stft, ep_dur, ep_f0, ep_g, ep_d = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        n_steps = 0

        for batch in loader:
            ph_ids = batch["ph_ids"].to(device, non_blocking=True)
            durations = batch["durations"].to(device, non_blocking=True)
            ph_mask = batch["ph_mask"].to(device, non_blocking=True)
            log_f0 = batch["log_f0"].to(device, non_blocking=True)
            uv = batch["uv"].to(device, non_blocking=True)
            fr_mask = batch["fr_mask"].to(device, non_blocking=True)
            wav = batch["wav"].to(device, non_blocking=True)

            h, pred_log_dur = model.encode_text(ph_ids)
            loss_dur = F.l1_loss(pred_log_dur[ph_mask], torch.log1p(durations)[ph_mask])

            expanded, pos_feat, _ = length_regulate(h, durations, max_len=log_f0.shape[1])
            exp_s, pos_s, f0_s, uv_s, wav_s = slice_frames_and_wav(
                expanded, pos_feat, log_f0, uv, wav, fr_mask,
                seg_frames=args.seg_frames, hop_length=cfg.hop_length,
            )

            use_gt_f0 = random.random() < tf_prob
            out = model.decode_frames(
                exp_s, pos_s,
                gt_log_f0=f0_s if use_gt_f0 else None,
                gt_uv=uv_s if use_gt_f0 else None,
            )
            pred_wav = out["wav"]

            uv_mask = uv_s > 0.5
            loss_f0 = F.l1_loss(out["pred_log_f0"][uv_mask], f0_s[uv_mask]) if uv_mask.any() else pred_wav.new_tensor(0.0)
            # First-order temporal delta-F0 loss preserves Mandarin tone contours & pitch dynamic range
            uv_pair = uv_mask[:, 1:] & uv_mask[:, :-1]
            if uv_pair.any():
                d_pred = out["pred_log_f0"][:, 1:] - out["pred_log_f0"][:, :-1]
                d_gt = f0_s[:, 1:] - f0_s[:, :-1]
                loss_df0 = F.l1_loss(d_pred[uv_pair], d_gt[uv_pair])
            else:
                loss_df0 = pred_wav.new_tensor(0.0)
            loss_uv = F.binary_cross_entropy_with_logits(out["pred_uv_logits"], uv_s)
            loss_mel = multi_mel_fn(pred_wav, wav_s)
            loss_stft = mr_stft(pred_wav, wav_s)

            loss_d_val = 0.0
            if use_gan:
                # Adaptive D-throttling (0.45): keeps Complex MS-STFTD + MPD sharp without collapsing G
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro, fo, _, _ = disc(wav_s, pred_wav.detach())
                    loss_d = discriminator_hinge_loss(ro, fo)
                loss_d_val = float(loss_d.item())
                last_d_ema = 0.9 * last_d_ema + 0.1 * loss_d_val
                if loss_d_val > 0.45:
                    opt_d.zero_grad(set_to_none=True)
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                    opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            mel_w = 25.0 if use_gan else 30.0
            stft_w = 1.5 if use_gan else 2.0
            loss_g_total = mel_w * loss_mel + stft_w * loss_stft + 2.0 * loss_dur + 3.0 * loss_f0 + 2.5 * loss_df0 + 1.0 * loss_uv
            loss_gan_val = 0.0
            if use_gan:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro, fo, rf, ff = disc(wav_s, pred_wav)
                    l_adv = generator_hinge_loss(fo)
                    l_fm = feature_matching_loss(rf, ff)
                # Properly balanced GAN + Feature Matching (replaces V3's 25x Mel-dominated regime)
                loss_g_total = loss_g_total + 1.0 * l_adv.float() + 4.0 * l_fm.float()
                loss_gan_val = float((l_adv + l_fm).item())

            loss_g_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt_g.step()

            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            ep_dur += float(loss_dur.item())
            ep_f0 += float(loss_f0.item())
            ep_g += loss_gan_val
            ep_d += loss_d_val
            n_steps += 1

        sched_g.step()
        if use_gan:
            sched_d.step()

        # Validation
        model.eval()
        val_mel, val_dur, val_f0, vn = 0.0, 0.0, 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                ph_ids = batch["ph_ids"].to(device)
                durations = batch["durations"].to(device)
                ph_mask = batch["ph_mask"].to(device)
                log_f0 = batch["log_f0"].to(device)
                uv = batch["uv"].to(device)
                wav = batch["wav"].to(device)
                fr_m = batch["fr_mask"].to(device)

                out = model(ph_ids, durations=durations, max_len=log_f0.shape[1])
                val_len = min(out["wav"].shape[1], wav.shape[1])
                wav_m = F.interpolate(fr_m.float().unsqueeze(1), size=val_len, mode="nearest").squeeze(1)
                val_mel += float(mel_loss_fn(out["wav"][:, :val_len] * wav_m, wav[:, :val_len] * wav_m).item())
                val_dur += float(F.l1_loss(out["pred_log_dur"][ph_mask], torch.log1p(durations)[ph_mask]).item())
                uvm = uv > 0.5
                if uvm.any():
                    val_f0 += float(F.l1_loss(out["pred_log_f0"][uvm], log_f0[uvm]).item())
                vn += 1

        val_mel /= max(vn, 1)
        val_dur /= max(vn, 1)
        val_f0 /= max(vn, 1)
        stage = "S2-GAN" if use_gan else "S1-WARM"
        elapsed = (time.time() - t0) / 60.0
        print(
            f"[{stage} ep {epoch:03d}/{total_epochs}] {elapsed:5.1f}m | "
            f"tr_mel={ep_mel/n_steps:.3f} stft={ep_stft/n_steps:.3f} dur={ep_dur/n_steps:.3f} f0={ep_f0/n_steps:.3f} "
            f"G={ep_g/n_steps:.2f} D={ep_d/n_steps:.2f} | "
            f"val_mel={val_mel:.3f} val_dur={val_dur:.3f} val_f0={val_f0:.3f}",
            flush=True,
        )

        if not use_gan and val_mel < best_val_mel:
            best_val_mel = val_mel
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / "best_s1.pt")
        if use_gan and epoch >= args.stage1_epochs + 5 and val_mel < best_s2_mel:
            best_s2_mel = val_mel
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / "best_s2.pt")
        if epoch in (args.stage1_epochs, total_epochs) or (use_gan and (epoch - args.stage1_epochs) % 15 == 0):
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / f"ep_{epoch:03d}.pt")

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": total_epochs, "val_mel": val_mel}, out_dir / "final.pt")
    print(f"Training complete! Best val_mel={best_val_mel:.4f}, final val_mel={val_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
