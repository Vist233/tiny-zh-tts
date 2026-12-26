"""
TinyZhTTS v10 — Low-LR Ultra-Smooth EMA (0.9995) + F0-Lock Polish starting from V7b or V8 checkpoints.
- Removes high-LR GAN jitter & pitch warble while preserving 24.2+ dB harmonic sharpness and 378x RT.
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_v7 import ShardDataset, collate_fn, decode_frames_bf16, length_regulate_fast, slice_frames_and_wav
from scripts.train_v8 import decode_v8_bf16, update_ema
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
from tiny_zh_tts.model_v8 import TinyZhTTSV8, TinyZhTTSV8Config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--tag", type=str, default="V10")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--gan-batch-size", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=6)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    shards = sorted(glob.glob(os.path.join(args.data_dir, "shard_*.pt")))
    ds = ShardDataset(shards)
    n_val = max(32, min(200, len(ds) // 50))
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [len(ds) - n_val, n_val], generator=torch.Generator().manual_seed(42)
    )
    loader = DataLoader(train_ds, batch_size=args.gan_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    is_v8 = ck["cfg"].get("arch") == "vocos_v8_adaln"
    if is_v8:
        cfg = TinyZhTTSV8Config(**ck["cfg"])
        model = TinyZhTTSV8(cfg).to(device)
        dec_fn = decode_v8_bf16
    else:
        cfg = TinyZhTTSConfig(**ck["cfg"])
        model = TinyZhTTS(cfg).to(device)
        dec_fn = decode_frames_bf16
    model.load_state_dict(ck["model"])
    ema_model = copy.deepcopy(model).eval()

    disc = CombinedDiscriminator().to(device)
    mr_stft = MultiResolutionSTFTLoss().to(device)
    multi_mel_fn = MultiScaleMelLoss(sr=cfg.sr).to(device)
    mel_loss_fn = MelSpectrogramLoss(sr=cfg.sr, n_fft=1024, hop_length=cfg.hop_length).to(device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=1.5e-4, betas=(0.8, 0.99), weight_decay=1e-4)
    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=args.epochs, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=args.epochs, eta_min=1e-5)

    print(f"[{args.tag}] Low-LR EMA Polish from {args.ckpt} ({'V8-AdaLN' if is_v8 else 'V6/V7-Vocos'}, G={model.count_parameters():,})", flush=True)
    best_val = 999.0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        # Warm up fresh discriminator for first 2 epochs before GAN gradient flows to G
        gan_on = epoch >= 3
        ep_mel, ep_stft, ep_f0, ep_g, ep_d = 0.0, 0.0, 0.0, 0.0, 0.0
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

            out = dec_fn(model, exp_s, pos_s, gt_log_f0=None, gt_uv=None)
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
            # Strong F0/delta-F0 lock + balanced Mel + sharp GAN polish
            loss_g_total = (
                24.0 * loss_mel
                + 1.2 * loss_stft
                + 2.5 * loss_dur
                + 4.5 * loss_f0
                + 3.5 * loss_df0
                + 1.5 * loss_uv
            )
            loss_gan_val = 0.0
            if gan_on:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro, fo, rf, ff = disc(wav_s, pred_wav)
                    l_adv = generator_hinge_loss(fo)
                    l_fm = feature_matching_loss(rf, ff)
                loss_g_total = loss_g_total + 1.2 * l_adv.float() + 4.5 * l_fm.float()
                loss_gan_val = float((l_adv + l_fm).item())

            loss_g_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.5)
            opt_g.step()
            update_ema(ema_model, model, decay=0.9995)

            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            ep_f0 += float(loss_f0.item())
            ep_g += loss_gan_val
            ep_d += loss_d_val
            n_steps += 1

        sched_g.step()
        sched_d.step()

        ema_model.eval()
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
                    h, pred_log_dur = ema_model.encode_text(ph_ids)
                expanded, pos_feat, _ = length_regulate_fast(h.float(), durations, max_len=log_f0.shape[1])
                out = dec_fn(ema_model, expanded, pos_feat)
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
        elapsed = (time.time() - t0) / 60.0
        print(
            f"[{args.tag} ep {epoch:02d}/{args.epochs}] {elapsed:5.1f}m | "
            f"tr_mel={ep_mel/n_steps:.3f} stft={ep_stft/n_steps:.3f} f0={ep_f0/n_steps:.3f} "
            f"G={ep_g/n_steps:.2f} D={ep_d/n_steps:.2f} | "
            f"val_mel={val_mel:.3f} val_dur={val_dur:.3f} val_f0={val_f0:.3f}",
            flush=True,
        )
        if val_mel < best_val:
            best_val = val_mel
            torch.save({"model": ema_model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / "best_ema.pt")

    torch.save({"model": ema_model.state_dict(), "cfg": cfg.__dict__, "epoch": args.epochs, "val_mel": val_mel}, out_dir / "final_ema.pt")
    print(f"[{args.tag}] Polish complete! Best EMA={best_val:.4f}, final EMA={val_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
