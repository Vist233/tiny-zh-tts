# TinyZhTTS — 不到 1 MB 的开源离线中文语音合成模型

简体中文 | [English](README.en.md)

一个体积 **< 1 MiB** 的开源神经网络中文（普通话）语音合成模型（仅 **`828,749`** 参数），基于 Apache-2.0 协议的 [`hexgrad/Kokoro-82M-v1.1-zh`](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh)（`zf_001`）15,000 句语料蒸馏训练而成：

- **0-ms 精确时长对齐**：`hop_length=300` @ 24 kHz，使 `1 Kokoro pred_dur unit = 精确 2 帧`，彻底消除长句对齐漂移。
- **v10b 逐层 AdaLN 纯 Vocos 声码器（零合成正弦源/白噪声）**：移除了早期版本中容易在超小参数量下产生卡祖笛/金属嗡鸣的手写谐波源，回归纯 `ConvNeXt GELU → 直接复数 iSTFT(1024, 300)`，并通过独立 2 层 `PitchPredictor + ΔF0` 韵律损失驱动**逐层 AdaLN / FiLM 音高与清浊音调制**。
- **5 尺度复数 STFT 判别器 + 5 周期 MPD + 低学习率 EMA (`0.9995`) 精调**：消除末期 GAN 步间抖动，使频谱平坦度贴近 Teacher（`0.0425` vs `0.0409`）。
- **100% 离线运行**：支持纯浏览器本地推理（**零后端、零 `onnxruntime-web`、零外部 JS/WASM 库**，`13.1×` 实时）及轻量 Python ONNX 推理（无需 PyTorch，单核 **`377.3×` 实时**）。

## 实测指标（24 kHz）

| 指标 | Teacher (`Kokoro-82M-v1.1-zh`) | **TinyZhTTS v10b INT8 (ONNX)** | **TinyZhTTS v10b (`.tzts` 浏览器)** |
|---|---:|---:|---:|
| **参数量** | 82,000,000 | **828,749**（缩小 99×） | **828,749** |
| **原始模型体积** | 325 MB | **1,004.5 KB (0.981 MiB)** | **855.6 KB (0.836 MiB)** |
| **Brotli-11 压缩体积** | — | **700.4 KB (0.684 MiB)** | **773.5 KB (0.755 MiB)** |
| **独立中文前端 (`zh_lexicon.json`)** | `misaki[zh]` + `jieba` | **24.2 KB** br11（6,764 汉字 + 多音词） | **24.2 KB** br11 |
| **单核 CPU 推理速度** | — | **377.3× 实时** | **13.1× 实时**（纯 JS TypedArrays） |
| **100 句分层 `Eval-100` 总 CER** | 3.45% | **4.16%**（独立 24 KB 前端） | 与 INT8 权重一致 |
| ├ 日常口语 (`baseline`, 20 句) | 0.46% | **0.23%** | — |
| ├ 高频擦音 (`sibilants`, 20 句) | 6.44% | **7.16%** | — |
| ├ 四声变调 (`tone_prosody`, 15 句) | 4.87% | **4.22%** | — |
| └ 多音字/数字 (`frontend_stress`, 15 句) | 4.36% | **4.36%** | — |
| **50 句留出集 CER** | 3.64% | **4.80%**（独立前端）/ **4.18%**（`misaki`） | 与 INT8 权重一致 |

- **A/B 试听样本**（24 kHz WAV，位于 `samples/`）：
  - Teacher 参考音频：`samples/teacher_000.wav`
  - TinyZhTTS v10b INT8（`< 1 MiB`）：`samples/int8_000.wav`、`int8_001.wav`、`int8_002.wav`、`int8_003.wav`、`int8_004.wav`、`int8_006.wav`、`int8_007.wav`
- **分层评测基准**：见 [`eval/eval_100.json`](eval/eval_100.json) 与 [`eval/v10b_eval100.json`](eval/v10b_eval100.json)。

## 快速开始

### 1. 浏览器本地演示（零依赖，整站冷加载 < 0.8 MB）
```bash
git clone https://github.com/Vist233/tiny-zh-tts.git
cd tiny-zh-tts
python3 -m http.server 8080
# 浏览器打开 http://localhost:8080/
```
仓库根目录 `index.html` 可直接通过 **Cloudflare Pages**（Build command 留空，Output directory 填 `/`）零配置部署，无需任何后端服务。在线演示：[tts.zhangyvjing.com](https://tts.zhangyvjing.com/)。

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
- **v10b（当前版本）**：在 15,000 句语料上完成纯 Vocos + 逐层 AdaLN/FiLM 音高调制 + 35 轮低学习率超平滑 EMA (`0.9995`) 精调；彻底消除 v3–v5 合成正弦源带来的卡祖笛/金属嗡鸣，`Eval-100` 总 CER 降至 **`4.16%`**（日常口语 `0.23%`、擦音 `7.16%`、四声 `4.22%`），单核 CPU 提速 5× 至 **`377.3×` 实时**，纯 JS 浏览器推理 **`13.1×` 实时**，`.tzts` 仅 **`855.6 KB`**。
- **v6–v8**：验证移除手写合成源回归纯 Vocos 带来断崖式音质与速度提升，引入逐层 AdaLN 与 EMA (`0.999`)。
- **v3–v5**：尝试手写谐波/噪声源与超短窗 NSF，但在 `< 1 MB` 参数预算下产生高频毛刺与金属嗡鸣，后续全面弃用。
- **v1–v2**：确立 `hop=300` 0-ms 对齐框架（v2 CER `7.91%` / v1 `25.16%`）。

## 开源协议
Apache-2.0（基于 Apache-2.0 协议的 `hexgrad/Kokoro-82M-v1.1-zh` 蒸馏）。
