# TinyZhTTS — Sub-1 MiB Offline Mandarin Chinese TTS

[简体中文](README.md) | English

A **< 1 MiB** open-source neural Mandarin Chinese text-to-speech model (`828,749` parameters), distilled from 15,000 utterances of Apache-2.0 [`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (`zf_001`):

- **0-ms exact duration alignment** (`hop_length=300` @ 24 kHz → `1 Kokoro pred_dur unit = exactly 2 frames`)
- **v10b AdaLN Pure Vocos Vocoder (Zero Synthetic Sine/Noise Comb)**: Removes the rigid hand-coded harmonic/noise sources used in v3–v5 (which leaked metallic buzz under a sub-1 MB decoder budget), returning to pure `ConvNeXt GELU → direct complex iSTFT(1024, 300)` modulated at every layer via **AdaLN / FiLM** from a dedicated 2-layer `PitchPredictor` (`F0 + ΔF0` loss)
- **Balanced Complex MS-STFTD + 5-Period MPD + Low-LR EMA (`0.9995`) Polish**: Eliminates late-stage GAN jitter, matching Teacher spectral flatness (`0.0425` vs `0.0409`)

Runs 100% offline in Python (zero PyTorch, **`377.3×` real-time** on 1 CPU thread) or directly in a browser tab with **zero external JS/WASM libraries** (no `onnxruntime-web`, no server, **`13.1×` real-time** in pure JS). Live demo: [tts.zhangyvjing.com](https://tts.zhangyvjing.com/).

## Measured Benchmarks (24 kHz)

| Metric | Teacher (`Kokoro-82M-v1.1-zh`) | **TinyZhTTS v10b INT8 (ONNX)** | **TinyZhTTS v10b (`.tzts` Browser)** |
|---|---:|---:|---:|
| **Parameters** | 82,000,000 | **828,749** (99× fewer) | **828,749** |
| **Raw Model Size** | 325 MB | **1,004.5 KB (0.981 MiB)** | **855.6 KB (0.836 MiB)** |
| **Brotli-11 Model Size** | — | **700.4 KB (0.684 MiB)** | **773.5 KB (0.755 MiB)** |
| **Chinese Frontend (`zh_lexicon.json`)** | `misaki[zh]` + `jieba` | **24.2 KB** br11 (6,764 chars) | **24.2 KB** br11 |
| **1-Thread CPU Speed** | — | **377.3× real-time** | **13.1× real-time** (Pure JS TypedArrays) |
| **Stratified `Eval-100` Overall CER** | 3.45% | **4.16%** (standalone 24 KB FE) | Same weights as INT8 |
| ├ Conversational (`baseline`, 20 utts) | 0.46% | **0.23%** | — |
| ├ Sibilants/Fricatives (20 utts) | 6.44% | **7.16%** | — |
| ├ Mandarin Tones (`tone_prosody`, 15 utts) | 4.87% | **4.22%** | — |
| └ Polyphones/Numbers (15 utts) | 4.36% | **4.36%** | — |
| **Held-Out TEST-50 CER** | 3.64% | **4.80%** (standalone) / **4.18%** (`misaki`) | Same weights as INT8 |

- **A/B Listening Samples** (24 kHz WAVs in `samples/`):
  - Teacher reference: `samples/teacher_000.wav`
  - TinyZhTTS v10b INT8 (`< 1 MiB`): `samples/int8_000.wav`, `int8_001.wav`, `int8_002.wav`, `int8_003.wav`, `int8_004.wav`, `int8_006.wav`, `int8_007.wav`
- **Frozen Stratified Benchmark**: [`eval/eval_100.json`](eval/eval_100.json) and [`eval/v10b_eval100.json`](eval/v10b_eval100.json).

## Quick Start

### 1. Browser Demo (Zero Dependencies, < 0.8 MB Cold App)
```bash
git clone https://github.com/Vist233/tiny-zh-tts.git
cd tiny-zh-tts
python3 -m http.server 8080
# Open http://localhost:8080/
```
Deploy the repository root directly to **Cloudflare Pages** (build command empty, output directory `/`) — `index.html` loads `./models/tiny_zh_tts.tzts` and `./models/zh_lexicon.json` with zero backend.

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
- **v10b (current)**: Pure Vocos + per-layer AdaLN/FiLM pitch conditioning + 35-epoch low-LR EMA (`0.9995`) polish on 15k utterances; eliminates the metallic/kazoo buzz of v3–v5, reaches **`4.16%`** on stratified `Eval-100` (`0.23%` baseline, `7.16%` sibilants, `4.22%` tones), **`377.3×` RT** on 1 CPU thread, **`13.1×` RT** in pure JS, and **`855.6 KB`** `.tzts`.
- **v6–v8**: Removed synthetic sine/noise comb to return to Pure Vocos, added per-layer AdaLN and EMA (`0.999`).
- **v3–v5**: Tested hand-coded harmonic/noise sources and ultra-short-window NSF; abandoned due to metallic buzz under sub-1 MB decoder capacity.
- **v1–v2**: Established `hop=300` 0-ms exact alignment (v2 `7.91%` CER / v1 `25.16%`).

## License
Apache-2.0 (distilled from Apache-2.0 `hexgrad/Kokoro-82M-v1.1-zh`).
