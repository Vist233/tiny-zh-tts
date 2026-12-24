# TinyZhTTS — Sub-1 MB Offline Mandarin Chinese TTS

[简体中文](README.md) | English

A **< 1 MB** open-source neural Mandarin Chinese text-to-speech model (`833,862` parameters), distilled from Apache-2.0 [`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (`zf_001`) using:
- **0-ms exact duration alignment** (`hop_length=300` @ 24 kHz → `1 Kokoro pred_dur unit = exactly 2 frames`)
- **v4 Natural Source-Filter + Snake Periodic Vocoder**: Decoder `Snake` activation (`x + sin²(a·x)/a`), warmer glottal harmonic rolloff (`1/k^0.75`), expanded noise mixing (`0.25`), and smooth bounded phase (`π·tanh`) aimed at vocoder buzz (subjective listening not yet confirmed)
- **Complex MS-STFTD + 5-Period MPD Balanced GAN**: 5-scale complex (Real+Imag) spectrogram discriminators + 5-period MPD with 4-scale Multi-Scale Mel supervision

Runs 100% offline in Python (zero PyTorch) or directly in a browser tab with **zero external JS/WASM libraries** (no `onnxruntime-web`, no server, no GPU).

## Measured Benchmarks (Held-Out TEST-50, 24 kHz)

| Metric | Teacher (`Kokoro-82M-v1.1-zh`) | **TinyZhTTS v4 INT8 (ONNX)** | **TinyZhTTS v4 (`.tzts` Browser)** |
|---|---:|---:|---:|
| **Parameters** | 82,000,000 | **833,862** (98× fewer) | **833,862** |
| **Raw Model Size** | 325 MB | **978.5 KB (0.956 MB)** | **857.0 KB (0.837 MB)** |
| **Brotli-11 Model Size** | — | **705.7 KB (0.689 MB)** | **778.9 KB (0.761 MB)** |
| **Chinese Frontend (`zh_lexicon.json`)** | `misaki[zh]` + `jieba` | **24.2 KB** br11 (6,764 chars) | **24.2 KB** br11 |
| **1-Thread CPU Speed** | — | **73.3× real-time** | **14.0× real-time** (Pure JS TypedArrays) |
| **Whisper-medium Chinese CER** | 3.64% | **4.71%** (standalone FE) / **4.44%** (`misaki` FE) | Same weights as INT8 |

- **Zero quantization degradation**: FP32 (`4.98%` CER) vs INT8 (**`4.71%`** CER), improving over v3 (`5.07%`) by `0.36 pp`.
- **A/B Listening Samples** (24 kHz WAVs in `samples/`):
  - Teacher reference: `samples/teacher_000.wav`
  - TinyZhTTS v4 INT8 (`< 1 MB`): `samples/int8_000.wav`, `int8_001.wav`, `int8_002.wav`, `int8_003.wav`, `int8_004.wav`, `int8_006.wav`, `int8_007.wav`

## Quick Start

### 1. Browser Demo (Zero Dependencies, < 0.8 MB Cold App)
```bash
git clone https://github.com/Vist233/tiny-zh-tts.git
cd tiny-zh-tts
python3 -m http.server 8080
# Open http://localhost:8080/
```
You can deploy the repository root directly to **Cloudflare Pages** (build command empty, output directory `/`) — `index.html` loads `./models/tiny_zh_tts.tzts` and `./models/zh_lexicon.json` with zero backend.

### 2. Python Inference (Zero PyTorch)
```bash
pip install onnxruntime numpy soundfile
python3 -c '
import soundfile as sf
from tiny_zh_tts.infer import TinyZhTTSOnnx
tts = TinyZhTTSOnnx("models", use_int8=True, threads=1)
wav, dt = tts.synth("你好，这是一个不到一兆字节的开源中文语音合成模型。")
sf.write("out.wav", wav, 24000)
print(f"Synthesized {len(wav)/24000:.2f}s in {dt*1000:.1f}ms ({(len(wav)/24000)/dt:.1f}x RT)")
'
```

## Changelog
- **v4 (current)**: Decoder `Snake` periodic activation, warmer glottal rolloff (`1/k^0.75`), bounded `π·tanh` phase, 4-scale Mel loss, and 5-scale Complex MS-STFTD + 5-period MPD GAN — aimed at v3's residual robotic buzz (subjective listening not yet confirmed), standalone CER now **`4.71%`** (`14.0×` RT in pure JS, `< 1 MB`).
- **v3**: True time-domain 32-harmonic Source-Filter iSTFT vocoder (`5.07%` CER); much cleaner than v2 but mild metallic buzz remained.
- **v2 / v1**: `hop=300` 0-ms alignment (v2 `7.91%` CER) and initial baseline (v1 `25.16%` CER).

## License
Apache-2.0 (distilled from Apache-2.0 `hexgrad/Kokoro-82M-v1.1-zh`).
