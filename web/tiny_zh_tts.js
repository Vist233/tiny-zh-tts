/**
 * TinyZhTTS v6 — Zero-Dependency Pure-JS Mandarin TTS Inference Engine
 * Architecture: Pure Vocos (ConvNeXt GELU -> Direct Complex iSTFT, Zero Synthetic Sine/Noise Comb)
 * Loads single-file INT8 `.tzts` (~862 KB) + `zh_lexicon.json` (~24 KB br11).
 * Zero external libraries (no onnxruntime-web, no WASM, no server).
 */

function float16ToFloat32(h) {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

const INITIALS = new Set([
  "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h",
  "j", "q", "x", "zh", "ch", "sh", "r", "z", "c", "s",
]);

const INITIAL_IPA = {
  b: "p", p: "pʰ", m: "m", f: "f", d: "t", t: "tʰ", n: "n", l: "l",
  g: "k", k: "kʰ", h: "x", j: "tɕ", q: "tɕʰ", x: "ɕ",
  zh: "ʈʂ", ch: "ʈʂʰ", sh: "ʂ", r: "ɻ", z: "ts", c: "tsʰ", s: "s",
};

const FINAL_IPA = {
  a: "a", o: "o", e: "ɤ", i: "i", u: "u", v: "y", er: "ɚ",
  ai: "ai", ei: "ei", ao: "au", ou: "ou", an: "an", en: "ən", ang: "aŋ", eng: "əŋ", ong: "uŋ",
  ia: "ia", ie: "iɛ", iao: "iau", iu: "iou", iou: "iou", ian: "iɛn", in: "in", iang: "iaŋ", ing: "iŋ", iong: "yŋ",
  ua: "ua", uo: "uo", uai: "uai", ui: "uei", uei: "uei", uan: "uan", un: "uən", uen: "uən", uang: "uaŋ", ueng: "uəŋ",
  ve: "yɛ", ue: "yɛ", van: "yɛn", vn: "yn",
};

const TONE_MARKS = { 1: "˥", 2: "˧˥", 3: "˨˩˦", 4: "˥˩", 5: "" };
const PUNCT_MAP = {
  "，": ",", "。": ".", "！": "!", "？": "?", "；": ";", "：": ":", "、": ",",
  "（": "(", "）": ")", "「": '"', "」": '"', "“": '"', "”": '"', "—": "—", "…": "…",
};

function pinyinToIpa(py) {
  let s = py.trim().toLowerCase().replace("ü", "v").replace("u:", "v");
  let tone = 5;
  if (s.length && /[1-5]/.test(s[s.length - 1])) {
    tone = parseInt(s[s.length - 1], 10);
    s = s.slice(0, -1);
  }
  let init = "", fin = s;
  if (s.startsWith("y")) {
    const rest = s.slice(1);
    if (["u", "ue", "uan", "un"].includes(rest)) fin = "v" + rest.slice(1);
    else if (rest.startsWith("i")) fin = rest;
    else fin = "i" + rest;
  } else if (s.startsWith("w")) {
    const rest = s.slice(1);
    fin = rest.startsWith("u") ? rest : "u" + rest;
  } else if (s.length >= 2 && INITIALS.has(s.slice(0, 2))) {
    init = s.slice(0, 2); fin = s.slice(2);
  } else if (s.length >= 1 && INITIALS.has(s[0])) {
    init = s[0]; fin = s.slice(1);
  }
  if (["j", "q", "x"].includes(init) && fin.startsWith("u")) fin = "v" + fin.slice(1);
  let finIpa;
  if (fin === "i" && ["zh", "ch", "sh", "r"].includes(init)) finIpa = "ɻ̩";
  else if (fin === "i" && ["z", "c", "s"].includes(init)) finIpa = "ɹ̩";
  else finIpa = FINAL_IPA[fin] || fin;
  return (INITIAL_IPA[init] || "") + finIpa + (TONE_MARKS[tone] || "");
}

function linearUpsample1d(x, C, T, factor) {
  const Tout = T * factor;
  const out = new Float32Array(C * Tout);
  const invF = 1.0 / factor;
  for (let i = 0; i < Tout; i++) {
    const src = (i + 0.5) * invF - 0.5;
    let i0 = Math.floor(src);
    let i1 = i0 + 1;
    let w1 = src - i0;
    if (i0 < 0) { i0 = 0; i1 = 0; w1 = 0; }
    else if (i1 >= T) { i0 = T - 1; i1 = T - 1; w1 = 0; }
    const w0 = 1.0 - w1;
    for (let c = 0; c < C; c++) {
      const base = c * T;
      out[c * Tout + i] = x[base + i0] * w0 + x[base + i1] * w1;
    }
  }
  return out;
}

export class TinyZhTTS {
  constructor(cfg, weights, lexData) {
    this.cfg = cfg;
    this.w = weights;
    this.vocab = lexData.vocab;
    this.chars = lexData.chars;
    this.words = lexData.words || {};

    // Precompute radix-2 IFFT tables + Hann window for Vocos iSTFT (n_fft=1024 or 512)
    const nFft = cfg.istft_n_fft || 1024;
    const winLen = cfg.istft_win || nFft;
    const nBins = (nFft >> 1) + 1;
    this.istftNfft = nFft;
    this.istftHop = cfg.istft_hop || 300;
    this.istftBins = nBins;
    this.hann = new Float32Array(winLen);
    for (let i = 0; i < winLen; i++) {
      this.hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / winLen);
    }
    this.bitRev = new Int32Array(nFft);
    const bits = Math.log2(nFft) | 0;
    for (let i = 0; i < nFft; i++) {
      let r = 0, x = i;
      for (let b = 0; b < bits; b++) { r = (r << 1) | (x & 1); x >>= 1; }
      this.bitRev[i] = r;
    }
    this.fftCos = new Float32Array(nFft >> 1);
    this.fftSin = new Float32Array(nFft >> 1);
    for (let i = 0; i < (nFft >> 1); i++) {
      const ang = (2 * Math.PI * i) / nFft; // +2pi for IFFT
      this.fftCos[i] = Math.cos(ang);
      this.fftSin[i] = Math.sin(ang);
    }
  }

  _irfft(reHalf, imHalf, outRe, outIm) {
    const N = this.istftNfft, half = N >> 1, rev = this.bitRev;
    // Mirror Hermitian spectrum and bit-reverse load
    for (let k = 0; k <= half; k++) {
      outRe[rev[k]] = reHalf[k];
      outIm[rev[k]] = imHalf[k];
    }
    for (let k = 1; k < half; k++) {
      const m = N - k;
      outRe[rev[m]] = reHalf[k];
      outIm[rev[m]] = -imHalf[k];
    }
    for (let len = 2; len <= N; len <<= 1) {
      const h = len >> 1, step = N / len;
      for (let i = 0; i < N; i += len) {
        for (let j = 0; j < h; j++) {
          const tw = j * step;
          const wr = this.fftCos[tw], wi = this.fftSin[tw];
          const u = i + j, v = u + h;
          const tr = outRe[v] * wr - outIm[v] * wi;
          const ti = outRe[v] * wi + outIm[v] * wr;
          outRe[v] = outRe[u] - tr;
          outIm[v] = outIm[u] - ti;
          outRe[u] += tr;
          outIm[u] += ti;
        }
      }
    }
    const invN = 1.0 / N;
    for (let i = 0; i < N; i++) outRe[i] *= invN;
  }

  static async load(modelUrl, lexiconUrl) {
    const [mResp, lResp] = await Promise.all([fetch(modelUrl), fetch(lexiconUrl)]);
    const buf = await mResp.arrayBuffer();
    const lexData = await lResp.json();
    const view = new DataView(buf);
    const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
    if (magic !== "TZTS") throw new Error("Invalid .tzts header");
    const metaLen = view.getUint32(4, true);
    const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, metaLen)));
    const base = 8 + metaLen;

    const weights = {};
    for (const t of meta.tensors) {
      const total = t.shape.reduce((a, b) => a * b, 1);
      const out = new Float32Array(total);
      if (t.dtype === "q8_row") {
        const rows = t.shape[0], cols = total / rows;
        const scOff = base + t.scale_off;
        const qView = new Int8Array(buf, base + t.data_off, total);
        for (let r = 0; r < rows; r++) {
          const sc = float16ToFloat32(view.getUint16(scOff + r * 2, true));
          const rowOff = r * cols;
          for (let c = 0; c < cols; c++) out[rowOff + c] = qView[rowOff + c] * sc;
        }
      } else {
        const dOff = base + t.data_off;
        for (let i = 0; i < total; i++) out[i] = float16ToFloat32(view.getUint16(dOff + i * 2, true));
      }
      weights[t.name] = { data: out, shape: t.shape };
    }
    return new TinyZhTTS(meta.config, weights, lexData);
  }

  textToIds(text) {
    const tokens = [];
    const n = text.length;
    let i = 0;
    while (i < n) {
      let matched = false;
      for (const L of [4, 3, 2]) {
        if (i + L <= n) {
          const sub = text.slice(i, i + L);
          if (this.words[sub]) {
            for (const py of this.words[sub]) tokens.push(pinyinToIpa(py));
            i += L; matched = true; break;
          }
        }
      }
      if (matched) continue;
      const ch = text[i];
      if (this.chars[ch]) tokens.push(pinyinToIpa(this.chars[ch]));
      else if (PUNCT_MAP[ch]) tokens.push(PUNCT_MAP[ch]);
      else if (this.vocab[ch] !== undefined) tokens.push(ch);
      i += 1;
    }
    const ids = [0];
    for (const tok of tokens) {
      for (const c of tok) {
        if (this.vocab[c] !== undefined) ids.push(this.vocab[c]);
      }
    }
    ids.push(0);
    return ids;
  }

  _conv1d(x, Cin, T, prefix, stride = 1, dilation = 1, padOverride = null) {
    const wt = this.w[prefix + ".weight"];
    const bt = this.w[prefix + ".bias"];
    const [Cout, Cgrp, K] = wt.shape;
    const wd = wt.data, bd = bt ? bt.data : null;
    const isDepthwise = Cgrp === 1 && Cout === Cin;
    const pad = padOverride !== null ? padOverride : ((K - 1) * dilation) >> 1;
    const Tout = Math.floor((T + 2 * pad - dilation * (K - 1) - 1) / stride) + 1;
    const out = new Float32Array(Cout * Tout);

    if (isDepthwise) {
      for (let c = 0; c < Cout; c++) {
        const b = bd ? bd[c] : 0;
        const xOff = c * T, wOff = c * K, oOff = c * Tout;
        for (let t = 0; t < Tout; t++) {
          let sum = b;
          const base = t * stride - pad;
          for (let k = 0; k < K; k++) {
            const ti = base + k * dilation;
            if (ti >= 0 && ti < T) sum += x[xOff + ti] * wd[wOff + k];
          }
          out[oOff + t] = sum;
        }
      }
    } else if (K === 1 && stride === 1) {
      for (let co = 0; co < Cout; co++) {
        const b = bd ? bd[co] : 0;
        const wOff = co * Cin, oOff = co * Tout;
        for (let t = 0; t < Tout; t++) out[oOff + t] = b;
        for (let ci = 0; ci < Cin; ci++) {
          const wVal = wd[wOff + ci];
          const xOff = ci * T;
          for (let t = 0; t < Tout; t++) out[oOff + t] += x[xOff + t] * wVal;
        }
      }
    } else {
      for (let co = 0; co < Cout; co++) {
        const b = bd ? bd[co] : 0;
        const oOff = co * Tout;
        for (let t = 0; t < Tout; t++) out[oOff + t] = b;
        for (let ci = 0; ci < Cin; ci++) {
          const xOff = ci * T;
          const wOff = (co * Cin + ci) * K;
          for (let t = 0; t < Tout; t++) {
            const base = t * stride - pad;
            let sum = 0;
            for (let k = 0; k < K; k++) {
              const ti = base + k * dilation;
              if (ti >= 0 && ti < T) sum += x[xOff + ti] * wd[wOff + k];
            }
            out[oOff + t] += sum;
          }
        }
      }
    }
    return { data: out, T: Tout, C: Cout };
  }

  _snake1dInPlace(x, C, T, alphaName) {
    const aRaw = this.w[alphaName].data;
    for (let c = 0; c < C; c++) {
      const v = aRaw[c];
      const a = (v > 20 ? v : Math.log1p(Math.exp(v))) + 1e-4;
      const invA = 1.0 / a;
      const off = c * T;
      for (let t = 0; t < T; t++) {
        const xt = x[off + t];
        const s = Math.sin(a * xt);
        x[off + t] = xt + s * s * invA;
      }
    }
  }

  _layerNormTime(x, C, T, prefix) {
    const g = this.w[prefix + ".weight"].data;
    const b = this.w[prefix + ".bias"].data;
    const out = new Float32Array(C * T);
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let c = 0; c < C; c++) mean += x[c * T + t];
      mean /= C;
      let vr = 0;
      for (let c = 0; c < C; c++) { const d = x[c * T + t] - mean; vr += d * d; }
      const inv = 1 / Math.sqrt(vr / C + 1e-5);
      for (let c = 0; c < C; c++) out[c * T + t] = (x[c * T + t] - mean) * inv * g[c] + b[c];
    }
    return out;
  }

  _linearTime(x, Cin, T, prefix, actMode = "none", snakeAlphaName = null) {
    const wt = this.w[prefix + ".weight"];
    const bt = this.w[prefix + ".bias"];
    const Cout = wt.shape[0];
    const wd = wt.data, bd = bt.data;
    const out = new Float32Array(Cout * T);
    let snakeA = null;
    if (actMode === "snake" && snakeAlphaName && this.w[snakeAlphaName]) {
      const raw = this.w[snakeAlphaName].data;
      snakeA = new Float32Array(Cout);
      for (let c = 0; c < Cout; c++) {
        const v = raw[c];
        snakeA[c] = (v > 20 ? v : Math.log1p(Math.exp(v))) + 1e-4;
      }
    }
    for (let co = 0; co < Cout; co++) {
      const b = bd[co], wOff = co * Cin, oOff = co * T;
      for (let t = 0; t < T; t++) {
        let sum = b;
        for (let ci = 0; ci < Cin; ci++) sum += wd[wOff + ci] * x[ci * T + t];
        if (actMode === "gelu") {
          sum = 0.5 * sum * (1 + Math.tanh(0.7978845608 * (sum + 0.044715 * sum * sum * sum)));
        } else if (actMode === "snake" && snakeA) {
          const a = snakeA[co];
          const s = Math.sin(a * sum);
          sum = sum + (s * s) / a;
        }
        out[oOff + t] = sum;
      }
    }
    return out;
  }

  _convnextStack(x, C, T, prefix, nLayers, cond = null, condDim = 0) {
    let cur = x;
    for (let l = 0; l < nLayers; l++) {
      const p = `${prefix}.${l}`;
      let h = this._conv1d(cur, C, T, `${p}.dwconv`).data;
      h = this._layerNormTime(h, C, T, `${p}.norm`);
      if (cond && this.w[`${p}.film.weight`]) {
        const ss = this._linearTime(cond, condDim, T, `${p}.film`, "none");
        for (let c = 0; c < C; c++) {
          const off = c * T, sOff = (C + c) * T;
          for (let t = 0; t < T; t++) h[off + t] = h[off + t] * (1 + ss[off + t]) + ss[sOff + t];
        }
      }
      const snakeKey = `${p}.snake_alpha`;
      const hasSnake = !!this.w[snakeKey];
      h = this._linearTime(h, C, T, `${p}.pwconv1`, hasSnake ? "snake" : "gelu", snakeKey);
      const hidden = this.w[`${p}.pwconv1.weight`].shape[0];
      h = this._linearTime(h, hidden, T, `${p}.pwconv2`, "none");
      const gamma = this.w[`${p}.gamma`].data;
      const next = new Float32Array(C * T);
      for (let c = 0; c < C; c++) {
        const g = gamma[c], off = c * T;
        for (let t = 0; t < T; t++) next[off + t] = cur[off + t] + h[off + t] * g;
      }
      cur = next;
    }
    return cur;
  }

  _mrfSnakeStack(x, C, T, prefix, dilations) {
    let cur = x;
    for (let i = 0; i < dilations.length; i++) {
      const p = `${prefix}.${i}`;
      let h = this._conv1d(cur, C, T, `${p}.dw`, 1, dilations[i]).data;
      this._snake1dInPlace(h, C, T, `${p}.snake1.alpha`);
      h = this._conv1d(h, C, T, `${p}.pw1`, 1, 1).data;
      this._snake1dInPlace(h, C, T, `${p}.snake2.alpha`);
      h = this._conv1d(h, C, T, `${p}.pw2`, 1, 1).data;
      const gamma = this.w[`${p}.gamma`].data;
      const next = new Float32Array(C * T);
      for (let c = 0; c < C; c++) {
        const g = gamma[c], off = c * T;
        for (let t = 0; t < T; t++) next[off + t] = cur[off + t] + h[off + t] * g;
      }
      cur = next;
    }
    return cur;
  }

  synth(text, speed = 1.0) {
    const t0 = performance.now();
    const cfg = this.cfg;
    const ph = this.textToIds(text);
    const T_ph = ph.length;

    // 1. Text Encoder + Duration Predictor
    const phEmb = this.w["ph_emb.weight"].data, C_enc = cfg.enc_dim;
    const x = new Float32Array(C_enc * T_ph);
    for (let t = 0; t < T_ph; t++) {
      const pOff = ph[t] * C_enc;
      for (let c = 0; c < C_enc; c++) x[c * T_ph + t] = phEmb[pOff + c];
    }
    const h = this._convnextStack(x, C_enc, T_ph, "encoder", cfg.enc_layers);

    let dh = this._layerNormTime(this._conv1d(h, C_enc, T_ph, "dur_pred.conv1").data, C_enc, T_ph, "dur_pred.norm1");
    for (let i = 0; i < dh.length; i++) { const v = dh[i]; dh[i] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v))); }
    dh = this._layerNormTime(this._conv1d(dh, C_enc, T_ph, "dur_pred.conv2").data, C_enc, T_ph, "dur_pred.norm2");
    for (let i = 0; i < dh.length; i++) { const v = dh[i]; dh[i] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v))); }
    const logDur = this._linearTime(dh, C_enc, T_ph, "dur_pred.proj", "none");

    // 2. Length Regulator (0-ms exact alignment)
    const durs = new Int32Array(T_ph);
    let T_fr = 0;
    for (let i = 0; i < T_ph; i++) {
      const d = Math.min(80, Math.max(1, Math.round((Math.exp(logDur[i]) - 1) / Math.max(speed, 0.25))));
      durs[i] = d; T_fr += d;
    }
    T_fr = Math.max(T_fr, 1);
    const frameIn = new Float32Array((C_enc + 2) * T_fr);
    let cur = 0;
    for (let i = 0; i < T_ph; i++) {
      const d = durs[i], logD = Math.log1p(d) / 4.0;
      for (let k = 0; k < d; k++) {
        const tf = cur + k;
        for (let c = 0; c < C_enc; c++) frameIn[c * T_fr + tf] = h[c * T_ph + i];
        frameIn[C_enc * T_fr + tf] = d === 1 ? 0.5 : k / (d - 1);
        frameIn[(C_enc + 1) * T_fr + tf] = logD;
      }
      cur += d;
    }

    // 3. Frame Trunk + Dedicated PitchPredictor
    let fh = this._conv1d(frameIn, C_enc + 2, T_fr, "frame_in").data;
    fh = this._convnextStack(fh, cfg.frame_dim, T_fr, "frame_trunk", cfg.frame_layers);
    let phh = this._conv1d(fh, cfg.frame_dim, T_fr, "pitch_pred.in_proj").data;
    phh = this._convnextStack(phh, cfg.pitch_dim, T_fr, "pitch_pred.blocks", cfg.pitch_layers);
    const f0uv = this._conv1d(phh, cfg.pitch_dim, T_fr, "pitch_pred.out_proj").data;

    const decCat = new Float32Array((cfg.frame_dim + 2) * T_fr);
    decCat.set(fh, 0);
    const f0Arr = new Float32Array(T_fr), uvArr = new Float32Array(T_fr);
    for (let t = 0; t < T_fr; t++) {
      const lf0 = Math.min(6.5, Math.max(0, f0uv[t]));
      const uv = 1 / (1 + Math.exp(-f0uv[T_fr + t]));
      f0Arr[t] = Math.min(650.0, Math.max(0.0, Math.exp(lf0) - 1.0));
      uvArr[t] = uv;
      decCat[cfg.frame_dim * T_fr + t] = lf0 / 6.0;
      decCat[(cfg.frame_dim + 1) * T_fr + t] = uv;
    }

    // 4. Pure Vocos Decoder (supports both vocos_v6 and vocos_v8_adaln FiLM conditioning)
    let d = this._conv1d(decCat, cfg.frame_dim + 2, T_fr, "dec_in").data;
    let T_dec = T_fr;
    if ((cfg.hop_upsample || 1) > 1) {
      d = linearUpsample1d(d, cfg.dec_dim, T_fr, cfg.hop_upsample);
      T_dec = T_fr * cfg.hop_upsample;
    }
    let cond = null, condDim = 0;
    if (this.w["cond_enc.0.weight"]) {
      const f02 = decCat.subarray(cfg.frame_dim * T_fr, (cfg.frame_dim + 2) * T_fr);
      condDim = cfg.cond_dim || 16;
      let c1 = this._linearTime(f02, 2, T_fr, "cond_enc.0", "none");
      for (let i = 0; i < c1.length; i++) c1[i] = c1[i] / (1 + Math.exp(-c1[i])); // SiLU
      let c2 = this._linearTime(c1, condDim, T_fr, "cond_enc.2", "none");
      for (let i = 0; i < c2.length; i++) c2[i] = c2[i] / (1 + Math.exp(-c2[i])); // SiLU
      cond = c2;
    }
    d = this._convnextStack(d, cfg.dec_dim, T_dec, "dec_blocks", cfg.dec_layers, cond, condDim);
    d = this._layerNormTime(d, cfg.dec_dim, T_dec, "dec_norm");
    const raw = this._linearTime(d, cfg.dec_dim, T_dec, "istft_head", "none");

    // Replicate-pad 1 frame at right -> T_stft = T_dec + 1
    const T_stft = T_dec + 1;
    const nFft = this.istftNfft, iHop = this.istftHop, nBins = this.istftBins;
    const pad = nFft >> 1;
    const outLen = nFft + iHop * (T_stft - 1);
    const y = new Float32Array(outLen);
    const wSq = new Float32Array(outLen);
    const reHalf = new Float32Array(nBins), imHalf = new Float32Array(nBins);
    const bufRe = new Float32Array(nFft), bufIm = new Float32Array(nFft);

    for (let t = 0; t < T_stft; t++) {
      const tSrc = t < T_dec ? t : T_dec - 1;
      for (let b = 0; b < nBins; b++) {
        const lm = Math.min(4.0, Math.max(-10.0, raw[b * T_dec + tSrc]));
        const mag = Math.exp(lm);
        const phVal = raw[(nBins + b) * T_dec + tSrc];
        reHalf[b] = mag * Math.cos(phVal);
        imHalf[b] = mag * Math.sin(phVal);
      }
      this._irfft(reHalf, imHalf, bufRe, bufIm);
      const off = t * iHop;
      for (let k = 0; k < nFft; k++) {
        const w = this.hann[k];
        y[off + k] += bufRe[k] * w;
        wSq[off + k] += w * w;
      }
    }

    const wav = new Float32Array(outLen - 2 * pad);
    for (let i = 0; i < wav.length; i++) {
      const denom = wSq[i + pad];
      wav[i] = Math.min(1, Math.max(-1, denom > 1e-8 ? y[i + pad] / denom : 0));
    }
    const elapsedMs = performance.now() - t0;
    return { wav, sr: cfg.sr, elapsedMs, rtfX: (wav.length / cfg.sr) / (elapsedMs / 1000) };
  }
}

export function encodeWav(samples, sr = 24000) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const v = new DataView(buf);
  const ws = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  ws(0, "RIFF"); v.setUint32(4, 36 + samples.length * 2, true); ws(8, "WAVE");
  ws(12, "fmt "); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, sr * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  ws(36, "data"); v.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(44 + i * 2, s < 0 ? s * 32768 : s * 32767, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}
