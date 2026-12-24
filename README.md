# TinyZhTTS (v3) — Sub-1 MB Natural Mandarin Chinese TTS

A **< 1 MB** neural Mandarin Chinese text-to-speech model (`832,742` parameters), distilled from Apache-2.0 [`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (`zf_001`) using:
- **0-ms exact duration alignment** (`hop_length=300` @ 24 kHz → `1 Kokoro pred_dur unit = exactly 2 frames`)
- **True Time-Domain 32-Harmonic Source-Filter iSTFT Vocoder** (`H_harm * S_harm + H_noise * S_noise`) eliminating phase-vocoder metallic buzz
- **Balanced 2-Stage GAN training** (right-sized 757K MPD+MRD discriminator with adaptive D-throttling)

Runs 100% offline in Python (zero PyTorch) or directly in a browser tab with **zero external JS/WASM libraries** (no `onnxruntime-web`, no server, no GPU).

## Measured Benchmarks (Held-Out TEST-50, 24 kHz)

| Metric | Teacher (`Kokoro-82M-v1.1-zh`) | **TinyZhTTS v3 INT8 (ONNX)** | **TinyZhTTS v3 (`.tzts` Browser)** |
|---|---:|---:|---:|
| **Parameters** | 82,000,000 | **832,742** (98× fewer) | **832,742** |
| **Raw Model Size** | 325 MB | **973.6 KB (0.951 MB)** | **854.3 KB (0.834 MB)** |
| **Brotli-11 Model Size** | — | **699.3 KB (0.683 MB)** | **774.9 KB (0.757 MB)** |
| **Chinese Frontend (`zh_lexicon.json`)** | `misaki[zh]` + `jieba` | **24.2 KB** br11 (6,764 chars) | **24.2 KB** br11 |
| **1-Thread CPU Speed** | — | **75.3× real-time** (271s in 3.60s) | Pure JS TypedArrays |
| **Whisper-medium Chinese CER** | 3.64% | **5.07%** (standalone FE) / **4.00%** (`misaki` FE) | Same weights as INT8 |

- **Zero quantization degradation**: FP32 (`5.07%` CER) vs INT8 (`5.07%` CER) = **0.00 pp loss**.
- **Teacher-Student Differential Acoustics** (50 held-out sentences):
  - `crest_db`: Teacher `17.94` vs Student `17.11` (`-0.84 dB`)
  - `env_peakiness`: Teacher `2.35` vs Student `2.12` (no unnatural syllable spikes)
  - `f0_mean_hz`: Teacher `261.3 Hz` vs Student `254.5 Hz` (`val_f0 = 0.049`)
  - `hf_ratio (4–12 kHz)`: Teacher `0.0110` vs Student `0.0143`
- **A/B Listening Samples** (24 kHz WAVs in `samples/`):
  - Teacher reference: `samples/teacher_000.wav`
  - TinyZhTTS v3 INT8 (`< 1 MB`): `samples/int8_000.wav`, `int8_001.wav`, `int8_002.wav`, `int8_003.wav`, `int8_004.wav`, `int8_006.wav`, `int8_007.wav`

## Quick Start

### 1. Browser Demo (Zero Dependencies, < 0.8 MB Cold App)
```bash
git clone https://github.com/Vist233/tiny-zh-tts.git
cd tiny-zh-tts
python3 -m http.server 8080
# Open http://localhost:8080/
```
You can also deploy the repository root directly to **Cloudflare Pages** or **GitHub Pages** (build command empty, output directory `/`) — `index.html` loads `./models/tiny_zh_tts.tzts` and `./models/zh_lexicon.json` with zero backend.

## Roadmap
- **v3 (current)**: Clear articulation (`5.07%` / `4.00%` CER) and `0.00 pp` INT8 quantization loss, but mild mechanical/vocoder timbre is still audible in some utterances.
- **v4 (planned)**: Eliminate residual mechanical timbre via learnable harmonic rolloff + band-dependent aperiodicity, Snake periodic activations, and stronger MS-STFTD + MPD GAN supervision gated by UTMOS.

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

## License
Apache-2.0 (distilled from Apache-2.0 `hexgrad/Kokoro-82M-v1.1-zh`).
