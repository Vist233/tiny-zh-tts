"""
Fast BF16 + Zero-Sync Trainer for TinyZhTTS v6 (Pure Vocos, Zero Synthetic Sine/Noise Comb).
Supports:
  --variant 1024 : Arm A (hop_upsample=1, n_fft=1024, hop=300, dec_layers=4)
  --variant 512  : Arm B (hop_upsample=2, n_fft=512,  hop=150, dec_layers=5)
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tiny_zh_tts.losses import (
    CombinedDiscriminator,
    MelSpectrogramLoss,
    MultiResolutionSTFTLoss,
    MultiScaleMelLoss,
    discriminator_hinge_loss,
    feature_matching_loss,
    generator_hinge_loss,
)
from tiny_zh_tts.model import TinyZhTTS, TinyZhTTSConfig


def make_v6_config(variant: str) -> TinyZhTTSConfig:
    if variant == "512":
        return TinyZhTTSConfig(
            arch="vocos_v6",
            enc_dim=80, enc_layers=4,
            frame_dim=104, frame_layers=4,
            pitch_dim=56, pitch_layers=2,
            dec_dim=136, dec_layers=5,
            hop_upsample=2, istft_n_fft=512, istft_hop=150, istft_win=512,
        )
    return TinyZhTTSConfig(
        arch="vocos_v6",
        enc_dim=80, enc_layers=4,
        frame_dim=104, frame_layers=4,
        pitch_dim=56, pitch_layers=2,
        dec_dim=136, dec_layers=4,
        hop_upsample=1, istft_n_fft=1024, istft_hop=300, istft_win=1024,
    )


def length_regulate_fast(
    h: torch.Tensor,
    durations: torch.Tensor,
    max_len: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T_ph = h.shape
    device = h.device
    d_np = torch.clamp(torch.round(durations).long(), min=0).detach().cpu().numpy()
    lengths_np = d_np.sum(axis=1)
    T_fr = int(lengths_np.max()) if max_len is None else int(max_len)
    T_fr = max(T_fr, 1)

    idx_np = np.zeros((B, T_fr), dtype=np.int64)
    mask_np = np.zeros((B, T_fr), dtype=np.float32)
    pos_np = np.zeros((B, 2, T_fr), dtype=np.float32)
    for b in range(B):
        cur = 0
        row = d_np[b]
        for t in range(T_ph):
            d = int(row[t])
            if d <= 0:
                continue
            if cur >= T_fr:
                break
            take = min(d, T_fr - cur)
            idx_np[b, cur : cur + take] = t
            mask_np[b, cur : cur + take] = 1.0
            if d == 1:
                pos_np[b, 0, cur] = 0.5
            else:
                pos_np[b, 0, cur : cur + take] = np.linspace(0.0, 1.0, d, dtype=np.float32)[:take]
            pos_np[b, 1, cur : cur + take] = math.log1p(d) / 4.0
            cur += take

    idx_t = torch.from_numpy(idx_np).to(device, non_blocking=True)
    mask_t = torch.from_numpy(mask_np).to(device, non_blocking=True).to(h.dtype)
    pos_feat = torch.from_numpy(pos_np).to(device, non_blocking=True).to(h.dtype)
    expanded = torch.gather(h, 2, idx_t.unsqueeze(1).expand(-1, C, -1)) * mask_t.unsqueeze(1)
    lengths = torch.from_numpy(lengths_np).to(device, non_blocking=True)
    return expanded, pos_feat, lengths


def decode_frames_bf16(
    model: TinyZhTTS,
    expanded: torch.Tensor,
    pos_feat: torch.Tensor,
    gt_log_f0: Optional[torch.Tensor] = None,
    gt_uv: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mag, phase, pred_log_f0, pred_uv_logits, pred_uv = model.predict_istft(
            expanded, pos_feat, gt_log_f0=gt_log_f0, gt_uv=gt_uv
        )
    mag_f = mag.float()
    phase_f = phase.float()
    spec = torch.complex(mag_f * torch.cos(phase_f), mag_f * torch.sin(phase_f))
    wav = torch.istft(
        spec,
        n_fft=model.cfg.istft_n_fft,
        hop_length=model.cfg.istft_hop,
        win_length=model.cfg.istft_win,
        window=model.istft_window,
        center=True,
    )
    return {
        "wav": wav,
        "pred_log_f0": pred_log_f0.float(),
        "pred_uv_logits": pred_uv_logits.float(),
        "pred_uv": pred_uv.float(),
    }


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
    ap.add_argument("--variant", type=str, choices=["1024", "512"], default="1024")
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gan-batch-size", type=int, default=24)
    ap.add_argument("--stage1-epochs", type=int, default=90)
    ap.add_argument("--stage2-epochs", type=int, default=90)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--num-workers", type=int, default=3)
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(glob.glob(os.path.join(args.data_dir, "shard_*.pt")))
    assert len(shards) >= 1, f"No shards in {args.data_dir}"
    ds = ShardDataset(shards)
    n_val = max(32, min(200, len(ds) // 50))
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(42)
    )

    loader_s1 = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, collate_fn=collate_fn, drop_last=True)
    loader_s2 = DataLoader(train_ds, batch_size=args.gan_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    cfg = make_v6_config(args.variant)
    model = TinyZhTTS(cfg).to(device)
    disc = CombinedDiscriminator().to(device)
    disc_params = sum(p.numel() for p in disc.parameters())
    tag = f"V6-{args.variant}"
    print(f"[{tag}] Pure Vocos params: G={model.count_parameters():,} | D={disc_params:,}", flush=True)

    start_epoch = 1
    if args.resume and os.path.isfile(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        print(f"[{tag}] Resumed from {args.resume} -> ep {start_epoch}", flush=True)

    mr_stft = MultiResolutionSTFTLoss().to(device)
    multi_mel_fn = MultiScaleMelLoss(sr=cfg.sr).to(device)
    mel_loss_fn = MelSpectrogramLoss(sr=cfg.sr, n_fft=1024, hop_length=cfg.hop_length).to(device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=min(args.lr * 0.35, 2.0e-4), betas=(0.8, 0.99), weight_decay=1e-4)

    total_epochs = args.stage1_epochs + args.stage2_epochs
    rem_epochs = max(1, total_epochs - start_epoch + 1)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=rem_epochs, eta_min=2e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(args.stage2_epochs, 1), eta_min=1e-5)

    best_val_mel = 999.0
    best_s2_mel = 999.0
    t0 = time.time()

    for epoch in range(start_epoch, total_epochs + 1):
        model.train()
        use_gan = epoch > args.stage1_epochs
        loader = loader_s2 if use_gan else loader_s1
        tf_prob = max(0.0, 1.0 - epoch / max(1, int(args.stage1_epochs * 0.45)))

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

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h, pred_log_dur = model.encode_text(ph_ids)
            loss_dur = F.l1_loss(pred_log_dur.float()[ph_mask], torch.log1p(durations)[ph_mask])

            expanded, pos_feat, _ = length_regulate_fast(h.float(), durations, max_len=log_f0.shape[1])
            exp_s, pos_s, f0_s, uv_s, wav_s = slice_frames_and_wav(
                expanded, pos_feat, log_f0, uv, wav, fr_mask,
                seg_frames=args.seg_frames, hop_length=cfg.hop_length,
            )

            use_gt_f0 = random.random() < tf_prob
            out = decode_frames_bf16(
                model, exp_s, pos_s,
                gt_log_f0=f0_s if use_gt_f0 else None,
                gt_uv=uv_s if use_gt_f0 else None,
            )
            pred_wav = out["wav"]

            uv_mask = uv_s > 0.5
            loss_f0 = F.l1_loss(out["pred_log_f0"][uv_mask], f0_s[uv_mask]) if uv_mask.any() else pred_wav.new_tensor(0.0)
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
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro, fo, _, _ = disc(wav_s, pred_wav.detach())
                    loss_d = discriminator_hinge_loss(ro, fo)
                loss_d_val = float(loss_d.item())
                if loss_d_val > 0.45:
                    opt_d.zero_grad(set_to_none=True)
                    loss_d.backward()
                    torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                    opt_d.step()

            opt_g.zero_grad(set_to_none=True)
            # Vocos-calibrated GAN weights: strong Mel+STFT + sharp Adv+FM
            mel_w = 35.0 if use_gan else 30.0
            stft_w = 1.5 if use_gan else 2.0
            loss_g_total = mel_w * loss_mel + stft_w * loss_stft + 2.0 * loss_dur + 3.0 * loss_f0 + 2.5 * loss_df0 + 1.0 * loss_uv
            loss_gan_val = 0.0
            if use_gan:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro, fo, rf, ff = disc(wav_s, pred_wav)
                    l_adv = generator_hinge_loss(fo)
                    l_fm = feature_matching_loss(rf, ff)
                loss_g_total = loss_g_total + 1.0 * l_adv.float() + 3.0 * l_fm.float()
                loss_gan_val = float((l_adv + l_fm).item())

            loss_g_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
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

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h, pred_log_dur = model.encode_text(ph_ids)
                expanded, pos_feat, _ = length_regulate_fast(h.float(), durations, max_len=log_f0.shape[1])
                out = decode_frames_bf16(model, expanded, pos_feat)
                val_len = min(out["wav"].shape[1], wav.shape[1])
                wav_m = F.interpolate(fr_m.float().unsqueeze(1), size=val_len, mode="nearest").squeeze(1)
                val_mel += float(mel_loss_fn(out["wav"][:, :val_len] * wav_m, wav[:, :val_len] * wav_m).item())
                val_dur += float(F.l1_loss(pred_log_dur.float()[ph_mask], torch.log1p(durations)[ph_mask]).item())
                uvm = uv > 0.5
                if uvm.any():
                    val_f0 += float(F.l1_loss(out["pred_log_f0"][uvm], log_f0[uvm]).item())
                vn += 1

        val_mel /= max(vn, 1)
        val_dur /= max(vn, 1)
        val_f0 /= max(vn, 1)
        stage = f"{tag}-S2" if use_gan else f"{tag}-S1"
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
        if epoch in (args.stage1_epochs, total_epochs):
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / f"ep_{epoch:03d}.pt")

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": total_epochs, "val_mel": val_mel}, out_dir / "final.pt")
    print(f"[{tag}] Training complete! Best S1={best_val_mel:.4f}, Best S2={best_s2_mel:.4f}, final={val_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
