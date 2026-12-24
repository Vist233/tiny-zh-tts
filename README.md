# TinyZhTTS — 不到 1 MB 的开源离线中文语音合成模型

简体中文 | [English](README.en.md)

一个体积 **< 1 MB** 的开源神经网络中文（普通话）语音合成模型（仅 **`832,742`** 参数），基于 Apache-2.0 协议的 [`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)（`zf_001`）蒸馏训练而成：

- **0-ms 精确时长对齐**：`hop_length=300` @ 24 kHz，使 `1 Kokoro pred_dur unit = 精确 2 帧`，消除长句对齐漂移。
- **真时域 32 谐波 Source-Filter iSTFT 声码器**：`H_harm * S_harm + H_noise * S_noise`，相比无相位约束声码器显著降低金属电音。
- **平衡两阶段 GAN 训练**：轻量 757K MPD + MRD 判别器配合自适应 `D` 限速。
- **100% 离线运行**：支持纯浏览器本地推理（**零后端、零 `onnxruntime-web`、零外部 JS/WASM 库**）及轻量 Python ONNX 推理（无需 PyTorch）。

## 实测指标（50 句留出集，24 kHz）

| 指标 | Teacher (`Kokoro-82M-v1.1-zh`) | **TinyZhTTS v3 INT8 (ONNX)** | **TinyZhTTS v3 (`.tzts` 浏览器)** |
|---|---:|---:|---:|
| **参数量** | 82,000,000 | **832,742**（缩小 98×） | **832,742** |
| **原始模型体积** | 325 MB | **973.6 KB (0.951 MB)** | **854.3 KB (0.834 MB)** |
| **Brotli-11 压缩体积** | — | **699.3 KB (0.683 MB)** | **774.9 KB (0.757 MB)** |
| **独立中文前端 (`zh_lexicon.json`)** | `misaki[zh]` + `jieba` | **24.2 KB** br11（6,764 汉字 + 多音词） | **24.2 KB** br11 |
| **单核 CPU 推理速度** | — | **75.3× 实时**（271s 音频耗时 3.60s） | **13.4× 实时**（纯 JS TypedArrays） |
| **Whisper-medium 中文 CER** | 3.64% | **5.07%**（独立前端）/ **4.00%**（`misaki` 前端） | 与 INT8 权重一致 |

- **INT8 量化零损失**：FP32（`5.07%` CER）与 INT8（`5.07%` CER）字错率完全一致（`0.00 pp` 损失）。
- **Teacher vs Student 声学差分审计**（50 句留出集）：
  - `crest_db`：Teacher `17.94` vs Student `17.11`（`-0.84 dB`）
  - `env_peakiness`：Teacher `2.35` vs Student `2.12`
  - `f0_mean_hz`：Teacher `261.3 Hz` vs Student `254.5 Hz`（`val_f0 = 0.049`）
  - `hf_ratio (4–12 kHz)`：Teacher `0.0110` vs Student `0.0143`
- **A/B 试听样本**（24 kHz WAV，位于 `samples/`）：
  - Teacher 参考音频：`samples/teacher_000.wav`
  - TinyZhTTS v3 INT8（`< 1 MB`）：`samples/int8_000.wav`、`int8_001.wav`、`int8_002.wav`、`int8_003.wav`、`int8_004.wav`、`int8_006.wav`、`int8_007.wav`

## 快速开始

### 1. 浏览器本地演示（零依赖，整站冷加载 < 0.8 MB）
```bash
git clone https://github.com/Vist233/tiny-zh-tts.git
cd tiny-zh-tts
python3 -m http.server 8080
# 浏览器打开 http://localhost:8080/
```
仓库根目录 `index.html` 可直接通过 **Cloudflare Pages**（Build command 留空，Output directory 填 `/`）零配置部署，无需任何后端服务。

### 2. Python 离线推理（无需 PyTorch）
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

## 当前版本与路线图
- **v3（当前版本）**：吐字清晰（`5.07%` / `4.00%` CER）、INT8 零精度损失、纯浏览器零依赖可运行；但在部分句段中仍带有可闻的轻微机械声。
- **v4（计划中）**：通过可学习谐波滚降 + 高频非周期（气声）混合、Snake 周期激活、以及更强的 MS-STFTD + MPD 判别器监督（结合 UTMOS 自然度门禁），彻底去除剩余机械感。

## 开源协议
Apache-2.0（基于 Apache-2.0 协议的 `hexgrad/Kokoro-82M-v1.1-zh` 蒸馏）。
