"""
TinyZhTTS v9 — Best-of-Breed Final Synthesis:
  - AdaLN per-layer F0/UV conditioning (from V8: fixed pitch warble & sibilants, baseline 0.23%)
  - Large-kernel Vocos ConvNeXt (k=11 vs k=7: +57% temporal receptive field for only +2.2K params!)
  - ZERO STFT-consistency drag (restores V7b's 24.16+ dB harmonic peak sharpness & low val_mel)
  - 3-Stage Schedule: 55 S1 -> 55 S2 Sharp GAN (EMA 0.999) -> 15 S3 Low-LR Polish (EMA 0.9995)
"""

from __future__ import annotations

import argparse
import copy
import glob
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.train_v7 import ShardDataset, collate_fn, length_regulate_fast, slice_frames_and_wav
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
from tiny_zh_tts.model_v8 import TinyZhTTSV8, TinyZhTTSV8Config


def make_v9_config() -> TinyZhTTSV8Config:
    return TinyZhTTSV8Config(
        arch="vocos_v8_adaln",
        enc_dim=76, enc_layers=4, enc_kernel=7,
        frame_dim=100, frame_layers=4, frame_kernel=7,
        pitch_dim=56, pitch_layers=2,
        dec_dim=136, dec_layers=4, dec_kernel=11,  # +57% temporal RF for +2.2K params
        cond_dim=16,
        hop_upsample=1, istft_n_fft=1024, istft_hop=300, istft_win=1024,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--gan-batch-size", type=int, default=40)
    ap.add_argument("--stage1-epochs", type=int, default=55)
    ap.add_argument("--stage2-epochs", type=int, default=55)
    ap.add_argument("--stage3-epochs", type=int, default=15)
    ap.add_argument("--seg-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-4)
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

    loader_s1 = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, collate_fn=collate_fn, drop_last=True)
    loader_s2 = DataLoader(train_ds, batch_size=args.gan_batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, persistent_workers=True, collate_fn=collate_fn, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    cfg = make_v9_config()
    model = TinyZhTTSV8(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    disc = CombinedDiscriminator().to(device)
    print(f"[V9-AdaLN-K11] params: G={model.count_parameters():,} | D={sum(p.numel() for p in disc.parameters()):,}", flush=True)

    mr_stft = MultiResolutionSTFTLoss().to(device)
    multi_mel_fn = MultiScaleMelLoss(sr=cfg.sr).to(device)
    mel_loss_fn = MelSpectrogramLoss(sr=cfg.sr, n_fft=1024, hop_length=cfg.hop_length).to(device)

    opt_g = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.8, 0.99), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(disc.parameters(), lr=min(args.lr * 0.4, 2.2e-4), betas=(0.8, 0.99), weight_decay=1e-4)

    s1_end = args.stage1_epochs
    s2_end = s1_end + args.stage2_epochs
    total_epochs = s2_end + args.stage3_epochs

    sched_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=s2_end, eta_min=8e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(args.stage2_epochs, 1), eta_min=3e-5)
    sched_g_s3 = None
    sched_d_s3 = None

    best_s1 = 999.0
    best_s2 = 999.0
    ema_started = False
    s3_started = False
    t0 = time.time()

    for epoch in range(1, total_epochs + 1):
        model.train()
        use_gan = epoch > s1_end
        in_s3 = epoch > s2_end

        if use_gan and not ema_started:
            ema_model.load_state_dict(model.state_dict())
            ema_started = True

        if in_s3 and not s3_started:
            # Stage 3: Low-LR polish starting from EMA weights with ultra-smooth EMA 0.9995
            model.load_state_dict(ema_model.state_dict())
            for pg in opt_g.param_groups:
                pg["lr"] = 8e-5
            for pg in opt_d.param_groups:
                pg["lr"] = 3e-5
            sched_g_s3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, T_max=max(args.stage3_epochs, 1), eta_min=1e-5)
            sched_d_s3 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, T_max=max(args.stage3_epochs, 1), eta_min=5e-6)
            s3_started = True
            print(f"[V9-AdaLN-K11] Entering Stage 3 Low-LR Polish (lr=8e-5->1e-5, EMA=0.9995)", flush=True)

        loader = loader_s2 if use_gan else loader_s1
        tf_prob = max(0.0, 1.0 - epoch / max(1, int(s1_end * 0.45)))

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
            out = decode_v8_bf16(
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
            mel_w = 20.0 if use_gan else 30.0
            stft_w = 1.2 if use_gan else 2.0
            loss_g_total = (
                mel_w * loss_mel
                + stft_w * loss_stft
                + 2.0 * loss_dur
                + 3.0 * loss_f0
                + 2.5 * loss_df0
                + 1.0 * loss_uv
            )
            loss_gan_val = 0.0
            if use_gan:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    ro, fo, rf, ff = disc(wav_s, pred_wav)
                    l_adv = generator_hinge_loss(fo)
                    l_fm = feature_matching_loss(rf, ff)
                loss_g_total = loss_g_total + 1.5 * l_adv.float() + 5.0 * l_fm.float()
                loss_gan_val = float((l_adv + l_fm).item())

            loss_g_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt_g.step()
            if use_gan:
                update_ema(ema_model, model, decay=0.9995 if in_s3 else 0.999)

            ep_mel += float(loss_mel.item())
            ep_stft += float(loss_stft.item())
            ep_dur += float(loss_dur.item())
            ep_f0 += float(loss_f0.item())
            ep_g += loss_gan_val
            ep_d += loss_d_val
            n_steps += 1

        if in_s3:
            sched_g_s3.step()
            sched_d_s3.step()
        else:
            sched_g.step()
            if use_gan:
                sched_d.step()

        eval_m = ema_model if use_gan else model
        eval_m.eval()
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
                    h, pred_log_dur = eval_m.encode_text(ph_ids)
                expanded, pos_feat, _ = length_regulate_fast(h.float(), durations, max_len=log_f0.shape[1])
                out = decode_v8_bf16(eval_m, expanded, pos_feat)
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
        stage = "V9-S3(POL)" if in_s3 else ("V9-S2(EMA)" if use_gan else "V9-S1")
        elapsed = (time.time() - t0) / 60.0
        print(
            f"[{stage} ep {epoch:03d}/{total_epochs}] {elapsed:5.1f}m | "
            f"tr_mel={ep_mel/n_steps:.3f} stft={ep_stft/n_steps:.3f} dur={ep_dur/n_steps:.3f} f0={ep_f0/n_steps:.3f} "
            f"G={ep_g/n_steps:.2f} D={ep_d/n_steps:.2f} | "
            f"val_mel={val_mel:.3f} val_dur={val_dur:.3f} val_f0={val_f0:.3f}",
            flush=True,
        )

        if not use_gan and val_mel < best_s1:
            best_s1 = val_mel
            torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / "best_s1.pt")
        if use_gan and epoch >= s1_end + 10 and val_mel < best_s2:
            best_s2 = val_mel
            torch.save({"model": ema_model.state_dict(), "cfg": cfg.__dict__, "epoch": epoch, "val_mel": val_mel}, out_dir / "best_s2_ema.pt")

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "epoch": total_epochs, "val_mel": val_mel}, out_dir / "final_raw.pt")
    torch.save({"model": ema_model.state_dict(), "cfg": cfg.__dict__, "epoch": total_epochs, "val_mel": val_mel}, out_dir / "final_ema.pt")
    print(f"[V9-AdaLN-K11] Complete! Best S1={best_s1:.4f}, Best S2/S3 EMA={best_s2:.4f}, final EMA={val_mel:.4f}", flush=True)


if __name__ == "__main__":
    main()
