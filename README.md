# TinyZhTTS — 不到 1 MB 的开源离线中文语音合成模型

简体中文 | [English](README.en.md)

一个体积 **< 1 MB** 的开源神经网络中文（普通话）语音合成模型（仅 **`833,862`** 参数），基于 Apache-2.0 协议的 [`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)（`zf_001`）蒸馏训练而成：

- **0-ms 精确时长对齐**：`hop_length=300` @ 24 kHz，使 `1 Kokoro pred_dur unit = 精确 2 帧`，消除长句对齐漂移。
- **v4 自然声门 + Snake 周期激活声码器**：解码器引入 `Snake` 周期激活（`x + sin²(a·x)/a`）、暖声门谐波滚降（`1/k^0.75`）、更充裕的气声噪声混合（`0.25`）与 `π·tanh` 平滑有界相位，针对金属电音设计（主观听感待用户确认）。
- **5 尺度复数 STFT 判别器 + 5 周期 MPD 平衡 GAN**：同时监督频谱实部与虚部相位结构，配合 4 尺度 Multi-Scale Mel 损失。
- **100% 离线运行**：支持纯浏览器本地推理（**零后端、零 `onnxruntime-web`、零外部 JS/WASM 库**）及轻量 Python ONNX 推理（无需 PyTorch）。

## 实测指标（50 句留出集，24 kHz）

| 指标 | Teacher (`Kokoro-82M-v1.1-zh`) | **TinyZhTTS v4 INT8 (ONNX)** | **TinyZhTTS v4 (`.tzts` 浏览器)** |
|---|---:|---:|---:|
| **参数量** | 82,000,000 | **833,862**（缩小 98×） | **833,862** |
| **原始模型体积** | 325 MB | **978.5 KB (0.956 MB)** | **857.0 KB (0.837 MB)** |
| **Brotli-11 压缩体积** | — | **705.7 KB (0.689 MB)** | **778.9 KB (0.761 MB)** |
| **独立中文前端 (`zh_lexicon.json`)** | `misaki[zh]` + `jieba` | **24.2 KB** br11（6,764 汉字 + 多音词） | **24.2 KB** br11 |
| **单核 CPU 推理速度** | — | **73.3× 实时** | **14.0× 实时**（纯 JS TypedArrays） |
| **Whisper-medium 中文 CER** | 3.64% | **4.71%**（独立前端）/ **4.44%**（`misaki` 前端） | 与 INT8 权重一致 |

- **INT8 量化零损失**：FP32（`4.98%` CER）vs INT8（**`4.71%`** CER），较 v3（`5.07%`）再降 `0.36 pp`。
- **A/B 试听样本**（24 kHz WAV，位于 `samples/`）：
  - Teacher 参考音频：`samples/teacher_000.wav`
  - TinyZhTTS v4 INT8（`< 1 MB`）：`samples/int8_000.wav`、`int8_001.wav`、`int8_002.wav`、`int8_003.wav`、`int8_004.wav`、`int8_006.wav`、`int8_007.wav`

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

## 版本迭代
- **v4（当前版本）**：引入解码器 `Snake` 周期激活、暖声门谐波滚降（`1/k^0.75`）、`π·tanh` 有界相位、4 尺度 Mel 与 5 尺度复数 STFT 判别器 + 5 周期 MPD，针对 v3 残余机械感设计（主观听感尚待人工试听确认），独立前端 CER 降至 **`4.71%`**，纯 JS 浏览器推理 **`14.0×` 实时**，模型仍严格 `< 1 MB`。
- **v3**：真时域 32 谐波 Source-Filter iSTFT 声码器（CER `5.07%`），较 v2 大幅改善但仍有轻微机械声。
- **v2 / v1**：`hop=300` 0-ms 对齐（v2 CER `7.91%`）与早期基线（v1 CER `25.16%`）。

## 开源协议
Apache-2.0（基于 Apache-2.0 协议的 `hexgrad/Kokoro-82M-v1.1-zh` 蒸馏）。
