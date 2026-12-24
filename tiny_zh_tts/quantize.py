"""
Export TinyZhTTS v4 (Source-Filter Harmonic+Noise iSTFT + Snake Decoder) to:
1) Split ONNX (encoder + decoder) with INT8 quantization (< 1 MB total raw, < 0.7 MB brotli)
2) Single-file compact binary (.tzts) with INT8 per-row quantization for zero-dependency JS/WASM
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from .model import TinyZhTTS


class _EncoderExport(nn.Module):
    def __init__(self, model: TinyZhTTS):
        super().__init__()
        self.model = model

    def forward(self, ph_ids: torch.Tensor):
        return self.model.encode_text(ph_ids)


class _DecoderExport(nn.Module):
    def __init__(self, model: TinyZhTTS):
        super().__init__()
        self.model = model

    def forward(self, expanded: torch.Tensor, pos_feat: torch.Tensor):
        h_harm_mag, h_harm_phase, h_noise_mag, pred_log_f0, _, pred_uv = self.model.predict_filter(expanded, pos_feat)
        return h_harm_mag, h_harm_phase, h_noise_mag, pred_log_f0, pred_uv


def export_onnx(
    model: TinyZhTTS,
    out_dir: str | Path,
    quantize_int8: bool = True,
    opset: int = 17,
) -> Dict[str, int]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = model.eval().cpu()

    enc_fp32 = out_dir / "encoder_fp32.onnx"
    dec_fp32 = out_dir / "decoder_fp32.onnx"

    ph_dummy = torch.randint(1, 170, (1, 16), dtype=torch.long)
    torch.onnx.export(
        _EncoderExport(model),
        (ph_dummy,),
        str(enc_fp32),
        input_names=["ph_ids"],
        output_names=["h", "log_dur"],
        dynamic_axes={"ph_ids": {1: "T_ph"}, "h": {2: "T_ph"}, "log_dur": {1: "T_ph"}},
        opset_version=opset,
        dynamo=False,
    )

    exp_dummy = torch.randn(1, model.cfg.enc_dim, 64, dtype=torch.float32)
    pos_dummy = torch.randn(1, 2, 64, dtype=torch.float32)
    torch.onnx.export(
        _DecoderExport(model),
        (exp_dummy, pos_dummy),
        str(dec_fp32),
        input_names=["expanded", "pos_feat"],
        output_names=["h_harm_mag", "h_harm_phase", "h_noise_mag", "pred_log_f0", "pred_uv"],
        dynamic_axes={
            "expanded": {2: "T_fr"},
            "pos_feat": {2: "T_fr"},
            "h_harm_mag": {2: "T_fr"},
            "h_harm_phase": {2: "T_fr"},
            "h_noise_mag": {2: "T_fr"},
            "pred_log_f0": {1: "T_fr"},
            "pred_uv": {1: "T_fr"},
        },
        opset_version=opset,
        dynamo=False,
    )

    sizes = {
        "encoder_fp32": enc_fp32.stat().st_size,
        "decoder_fp32": dec_fp32.stat().st_size,
    }

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        enc_q = out_dir / "encoder_int8.onnx"
        dec_q = out_dir / "decoder_int8.onnx"
        quantize_dynamic(str(enc_fp32), str(enc_q), weight_type=QuantType.QUInt8)
        quantize_dynamic(str(dec_fp32), str(dec_q), weight_type=QuantType.QUInt8)
        sizes["encoder_int8"] = enc_q.stat().st_size
        sizes["decoder_int8"] = dec_q.stat().st_size
        sizes["total_int8"] = sizes["encoder_int8"] + sizes["decoder_int8"]

    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(model.cfg.__dict__, f, indent=2)

    return sizes


def export_tzts_binary(model: TinyZhTTS, out_path: str | Path) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sd = model.eval().cpu().state_dict()

    header_entries = []
    blobs = bytearray()

    for name, tensor in sd.items():
        if name == "window":
            continue
        arr = tensor.detach().cpu().numpy().astype(np.float32)
        shape = list(arr.shape)

        if arr.ndim >= 2 and arr.size >= 256:
            flat = arr.reshape(shape[0], -1)
            scales = np.max(np.abs(flat), axis=1) / 127.0
            scales = np.where(scales == 0, 1.0, scales).astype(np.float16)
            q = np.clip(np.round(flat / scales.astype(np.float32)[:, None]), -127, 127).astype(np.int8)

            scale_off = len(blobs)
            scale_bytes = scales.tobytes()
            blobs.extend(scale_bytes)

            data_off = len(blobs)
            data_bytes = q.tobytes()
            blobs.extend(data_bytes)

            header_entries.append({
                "name": name,
                "dtype": "q8_row",
                "shape": shape,
                "scale_off": scale_off,
                "scale_len": len(scale_bytes),
                "data_off": data_off,
                "data_len": len(data_bytes),
            })
        else:
            f16 = arr.astype(np.float16)
            data_off = len(blobs)
            data_bytes = f16.tobytes()
            blobs.extend(data_bytes)
            header_entries.append({
                "name": name,
                "dtype": "f16",
                "shape": shape,
                "data_off": data_off,
                "data_len": len(data_bytes),
            })

    fmt = "tzts-v4" if getattr(model.cfg, "use_snake", False) else "tzts-v3"
    meta = {"format": fmt, "config": model.cfg.__dict__, "tensors": header_entries}
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    with open(out_path, "wb") as f:
        f.write(b"TZTS")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(blobs)

    return out_path.stat().st_size
