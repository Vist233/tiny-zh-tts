/**
 * TinyZhTTS v2 — Zero-Dependency Browser Chinese TTS Engine (Pure JS + TypedArrays).
 * Runs the packed .tzts INT8 model (~825 KB raw) + compact Chinese lexicon (~28 KB br)
 * directly in the browser with NO onnxruntime-web and NO server.
 */

const PUNCT_MAP = {
  "，": ", ", ",": ", ", "、": ", ", "；": "; ", ";": "; ", "：": ": ", ":": ": ",
  "。": ". ", ".": ". ", "…": ". ", "\n": ". ",
  "？": "? ", "?": "? ", "！": "! ", "!": "! ",
  " ": " ", "\t": " ", "—": ", ", "-": " "
};

const DIGITS_ZH = "零一二三四五六七八九";

function intToZh(n) {
  if (n === 0) return "零";
  if (n < 0) return "负" + intToZh(-n);
  if (n >= 100000000) return String(n).split("").map(c => DIGITS_ZH[+c]).join("");
  const units = [[10000,"万"],[1000,"千"],[100,"百"],[10,"十"],[1,""]];
  let out = "", rem = n, needZero = false;
  for (const [val, u] of units) {
    const q = Math.floor(rem / val);
    rem %= val;
    if (q > 0) {
      if (needZero) { out += "零"; needZero = false; }
      if (val === 10000 && q >= 10) out += intToZh(q) + u;
      else if (val === 10 && q === 1 && !out) out += "十";
      else out += DIGITS_ZH[q] + u;
    } else if (out) {
      needZero = true;
    }
  }
  return out;
}

function normalizeNumbers(text) {
  text = text.replace(/(\d+(?:\.\d+)?)%/g, (_, g) => "百分之" + normalizeNumbers(g));
  text = text.replace(/(\d+)\.(\d+)/g, (_, a, b) => intToZh(+a) + "点" + b.split("").map(c => DIGITS_ZH[+c]).join(""));
  text = text.replace(/(\d{4})年/g, (_, a) => a.split("").map(c => DIGITS_ZH[+c]).join("") + "年");
  text = text.replace(/\d+/g, s => (s.length > 6 || (s.length > 1 && s[0] === "0"))
    ? s.split("").map(c => DIGITS_ZH[+c]).join("")
    : intToZh(+s));
  return text.replaceAll("MB", "兆").replaceAll("KB", "千字节").replaceAll("AI", "人工智能");
}

function f16ToF32(h) {
  const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
}

function fftRadix2(re, im, inverse) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      let t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (inverse ? 2 : -2) * Math.PI / len;
    const wlenRe = Math.cos(ang), wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1, wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j], uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe; im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe; im[i + j + half] = uIm - vIm;
        const nwRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe; wRe = nwRe;
      }
    }
  }
  if (inverse) {
    const invN = 1 / n;
    for (let i = 0; i < n; i++) { re[i] *= invN; im[i] *= invN; }
  }
}

export class TinyZhTTS {
  constructor(cfg, weights, lexData) {
    this.cfg = cfg;
    this.w = weights;
    this.vocab = lexData.vocab;
    this.chars = lexData.chars;
    this.words = lexData.words || {};
    const winLen = cfg.win_length;
    this.hann = new Float32Array(winLen);
    for (let i = 0; i < winLen; i++) {
      this.hann[i] = 0.5 - 0.5 * Math.cos(2 * Math.PI * i / winLen);
    }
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
          const s = f16ToF32(view.getUint16(scOff + r * 2, true)), off = r * cols;
          for (let c = 0; c < cols; c++) out[off + c] = qView[off + c] * s;
        }
      } else {
        const dOff = base + t.data_off;
        for (let i = 0; i < total; i++) out[i] = f16ToF32(view.getUint16(dOff + i * 2, true));
      }
      weights[t.name] = { data: out, shape: t.shape };
    }
    return new TinyZhTTS(meta.config, weights, lexData);
  }

  textToIds(text) {
    text = normalizeNumbers(text);
    const items = [];
    for (let i = 0; i < text.length; ) {
      let matched = false;
      for (const wl of [4, 3, 2]) {
        const sub = text.slice(i, i + wl);
        if (sub in this.words) { items.push([sub, this.words[sub]]); i += wl; matched = true; break; }
      }
      if (matched) continue;
      const ch = text[i++];
      if (ch in PUNCT_MAP) items.push([ch, null]);
      else if (ch in this.chars) items.push([ch, this.chars[ch]]);
    }
    for (let i = 0; i < items.length - 1; i++) {
      const [ch, ps] = items[i], [, nps] = items[i + 1];
      if (!ps || !nps || ch.length !== 1) continue;
      const last = ps[ps.length - 1];
      if (last < "1" || last > "5") continue;
      const m = nps.match(/[1-5]/);
      if (!m) continue;
      const t1 = +last, t2 = +m[0];
      if (ch === "不" && t2 === 4) items[i][1] = ps.slice(0, -1) + "2";
      else if (ch === "一" && t1 === 1) {
        if (t2 === 4) items[i][1] = ps.slice(0, -1) + "2";
        else if (t2 <= 3) items[i][1] = ps.slice(0, -1) + "4";
      } else if (t1 === 3 && t2 === 3) items[i][1] = ps.slice(0, -1) + "2";
    }
    const psStr = items.map(([ch, ps]) => ps === null ? PUNCT_MAP[ch] : ps).join("").trim();
    const ids = [0];
    for (const ch of psStr) {
      if (ch in this.vocab) ids.push(this.vocab[ch]);
    }
    ids.push(0);
    return ids;
  }

  _conv1d(x, C_in, T, prefix, groups = 1) {
    const w = this.w[prefix + ".weight"], b = this.w[prefix + ".bias"];
    const C_out = w.shape[0], C_per_g = w.shape[1], K = w.shape[2], pad = K >> 1;
    const out = new Float32Array(C_out * T), wd = w.data, bd = b ? b.data : null;
    if (groups === C_in && C_out === C_in) {
      for (let c = 0; c < C_out; c++) {
        const bias = bd ? bd[c] : 0, xOff = c * T, wOff = c * K;
        for (let t = 0; t < T; t++) {
          let acc = bias;
          for (let k = 0; k < K; k++) {
            const ti = t + k - pad;
            if (ti >= 0 && ti < T) acc += x[xOff + ti] * wd[wOff + k];
          }
          out[xOff + t] = acc;
        }
      }
      return out;
    }
    for (let co = 0; co < C_out; co++) {
      const bias = bd ? bd[co] : 0, oOff = co * T;
      for (let t = 0; t < T; t++) out[oOff + t] = bias;
      for (let ci = 0; ci < C_in; ci++) {
        const xOff = ci * T, wBase = (co * C_per_g + ci) * K;
        if (K === 1) {
          const wv = wd[wBase];
          for (let t = 0; t < T; t++) out[oOff + t] += x[xOff + t] * wv;
        } else {
          for (let k = 0; k < K; k++) {
            const wv = wd[wBase + k], shift = k - pad;
            const tStart = Math.max(0, -shift), tEnd = Math.min(T, T - shift);
            for (let t = tStart; t < tEnd; t++) out[oOff + t] += x[xOff + t + shift] * wv;
          }
        }
      }
    }
    return out;
  }

  _layerNormTime(x, C, T, prefix) {
    const gw = this.w[prefix + ".weight"].data, gb = this.w[prefix + ".bias"].data;
    const out = new Float32Array(C * T);
    for (let t = 0; t < T; t++) {
      let mean = 0;
      for (let c = 0; c < C; c++) mean += x[c * T + t];
      mean /= C;
      let vs = 0;
      for (let c = 0; c < C; c++) { const d = x[c * T + t] - mean; vs += d * d; }
      const inv = 1 / Math.sqrt(vs / C + 1e-5);
      for (let c = 0; c < C; c++) out[c * T + t] = (x[c * T + t] - mean) * inv * gw[c] + gb[c];
    }
    return out;
  }

  _linearTime(x, C_in, T, prefix, gelu = false) {
    const w = this.w[prefix + ".weight"], b = this.w[prefix + ".bias"].data;
    const C_out = w.shape[0], wd = w.data, out = new Float32Array(C_out * T);
    const SQRT2_INV = 0.7071067811865476;
    for (let co = 0; co < C_out; co++) {
      const oOff = co * T, wOff = co * C_in, bias = b[co];
      for (let t = 0; t < T; t++) out[oOff + t] = bias;
      for (let ci = 0; ci < C_in; ci++) {
        const wv = wd[wOff + ci], xOff = ci * T;
        for (let t = 0; t < T; t++) out[oOff + t] += x[xOff + t] * wv;
      }
      if (gelu) {
        for (let t = 0; t < T; t++) {
          const v = out[oOff + t], z = Math.abs(v * SQRT2_INV), tt = 1 / (1 + 0.3275911 * z);
          const erf = 1 - (((((1.061405429 * tt - 1.453152027) * tt) + 1.421413741) * tt - 0.284496736) * tt + 0.254829592) * tt * Math.exp(-z * z);
          out[oOff + t] = 0.5 * v * (1 + (v >= 0 ? erf : -erf));
        }
      }
    }
    return out;
  }

  _convnextStack(x, C, T, prefix, nLayers) {
    for (let i = 0; i < nLayers; i++) {
      const p = `${prefix}.${i}`;
      let h = this._conv1d(x, C, T, `${p}.dwconv`, C);
      h = this._layerNormTime(h, C, T, `${p}.norm`);
      const snakeW = this.w[`${p}.snake_alpha`];
      if (snakeW) {
        h = this._linearTime(h, C, T, `${p}.pwconv1`, false);
        const hidden = snakeW.shape[0], ad = snakeW.data;
        for (let c = 0; c < hidden; c++) {
          const a = Math.abs(ad[c]) + 1e-4, off = c * T;
          for (let t = 0; t < T; t++) {
            const v = h[off + t], s = Math.sin(a * v);
            h[off + t] = v + (s * s) / a;
          }
        }
      } else {
        h = this._linearTime(h, C, T, `${p}.pwconv1`, true);
      }
      const hidden = this.w[`${p}.pwconv1.weight`].shape[0];
      h = this._linearTime(h, hidden, T, `${p}.pwconv2`, false);
      const gamma = this.w[`${p}.gamma`].data;
      const next = new Float32Array(C * T);
      for (let c = 0; c < C; c++) {
        const g = gamma[c], off = c * T;
        for (let t = 0; t < T; t++) next[off + t] = x[off + t] + h[off + t] * g;
      }
      x = next;
    }
    return x;
  }

  synth(text, speed = 1.0) {
    const t0 = performance.now();
    const cfg = this.cfg;
    const ph = this.textToIds(text);
    const T_ph = ph.length;

    const phEmb = this.w["ph_emb.weight"].data, C_enc = cfg.enc_dim;
    const x = new Float32Array(C_enc * T_ph);
    for (let t = 0; t < T_ph; t++) {
      const pOff = ph[t] * C_enc;
      for (let c = 0; c < C_enc; c++) x[c * T_ph + t] = phEmb[pOff + c];
    }

    const h = this._convnextStack(x, C_enc, T_ph, "encoder", cfg.enc_layers);
    let dh = this._layerNormTime(this._conv1d(h, C_enc, T_ph, "dur_pred.conv1"), C_enc, T_ph, "dur_pred.norm1");
    for (let i = 0; i < dh.length; i++) { const v = dh[i]; dh[i] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v))); }
    dh = this._layerNormTime(this._conv1d(dh, C_enc, T_ph, "dur_pred.conv2"), C_enc, T_ph, "dur_pred.norm2");
    for (let i = 0; i < dh.length; i++) { const v = dh[i]; dh[i] = 0.5 * v * (1 + Math.tanh(0.7978845608 * (v + 0.044715 * v * v * v))); }
    const logDur = this._linearTime(dh, C_enc, T_ph, "dur_pred.proj", false);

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

    let fh = this._conv1d(frameIn, C_enc + 2, T_fr, "frame_in");
    fh = this._convnextStack(fh, cfg.frame_dim, T_fr, "frame_trunk", cfg.frame_layers);
    const f0uv = this._conv1d(fh, cfg.frame_dim, T_fr, "f0_head");

    // V3 Source-Filter Decoder: condition on (log_f0/6, uv) -> predict (H_harm_mag, H_harm_phase, H_noise_mag)
    const decCat = new Float32Array((cfg.frame_dim + 2) * T_fr);
    decCat.set(fh, 0);
    const lf0Arr = new Float32Array(T_fr), uvArr = new Float32Array(T_fr);
    for (let t = 0; t < T_fr; t++) {
      const lf0 = Math.min(6.5, Math.max(0, f0uv[t]));
      const uv = 1 / (1 + Math.exp(-f0uv[T_fr + t]));
      lf0Arr[t] = lf0; uvArr[t] = uv;
      decCat[cfg.frame_dim * T_fr + t] = lf0 / 6.0;
      decCat[(cfg.frame_dim + 1) * T_fr + t] = uv;
    }

    let dec = this._conv1d(decCat, cfg.frame_dim + 2, T_fr, "dec_in");
    dec = this._convnextStack(dec, cfg.dec_dim, T_fr, "decoder", cfg.dec_layers);
    dec = this._layerNormTime(dec, cfg.dec_dim, T_fr, "dec_norm");
    const filt = this._linearTime(dec, cfg.dec_dim, T_fr, "filter_head", false);

    // Physical 32-harmonic glottal excitation + Gaussian noise at 24 kHz
    const nFft = cfg.n_fft, hop = cfg.hop_length, nBins = (nFft >> 1) + 1;
    const T_wav = Math.max((T_fr - 1) * hop, hop);
    const harmWav = new Float32Array(T_wav);
    const noiseWav = new Float32Array(T_wav);
    const H = cfg.n_harmonics || 32;
    const tilt = cfg.glottal_tilt ?? 0.5;
    const noiseScale = cfg.noise_scale ?? 0.1;
    const boundedPhase = cfg.use_snake === true;
    const invSqrtH = 1 / Math.sqrt(H);
    const nyq = 0.46 * cfg.sr;
    const phaseScale = 2 * Math.PI / cfg.sr;
    const ampK = new Float32Array(H);
    for (let k = 0; k < H; k++) ampK[k] = 1 / Math.pow(k + 1, tilt);

    let phase = 0;
    let seed = 123456789;
    const randn = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u1 = Math.max(1e-7, seed / 4294967296);
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const u2 = seed / 4294967296;
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };

    for (let n = 0; n < T_wav; n++) {
      const pos = T_wav > 1 ? (n / (T_wav - 1)) * (T_fr - 1) : 0;
      const i0 = Math.floor(pos), i1 = Math.min(T_fr - 1, i0 + 1), frac = pos - i0;
      const lf0 = lf0Arr[i0] * (1 - frac) + lf0Arr[i1] * frac;
      const uv = uvArr[i0] * (1 - frac) + uvArr[i1] * frac;
      const f0Hz = Math.min(650, Math.max(0, Math.exp(lf0) - 1));
      phase += phaseScale * f0Hz;
      if (uv > 1e-4 && f0Hz > 20) {
        let s = 0;
        for (let k = 0; k < H; k++) {
          if (f0Hz * (k + 1) < nyq) s += ampK[k] * Math.sin(phase * (k + 1));
        }
        harmWav[n] = s * uv * invSqrtH;
      }
      noiseWav[n] = randn() * noiseScale;
    }

    // Center-padded STFT of harmWav & noiseWav -> filter -> 1-pass iSTFT
    const pad = nFft >> 1;
    const reflectGet = (arr, idx) => {
      const L = arr.length;
      if (idx < 0) return arr[Math.min(L - 1, -idx)];
      if (idx >= L) return arr[Math.max(0, 2 * L - 2 - idx)];
      return arr[idx];
    };

    const outLen = nFft + hop * (T_fr - 1);
    const y = new Float32Array(outLen), wSq = new Float32Array(outLen);
    const hRe = new Float32Array(nFft), hIm = new Float32Array(nFft);
    const nRe = new Float32Array(nFft), nIm = new Float32Array(nFft);
    const oRe = new Float32Array(nFft), oIm = new Float32Array(nFft);

    for (let t = 0; t < T_fr; t++) {
      const baseOff = t * hop - pad;
      for (let k = 0; k < nFft; k++) {
        const w = this.hann[k];
        hRe[k] = reflectGet(harmWav, baseOff + k) * w; hIm[k] = 0;
        nRe[k] = reflectGet(noiseWav, baseOff + k) * w; nIm[k] = 0;
      }
      fftRadix2(hRe, hIm, false);
      fftRadix2(nRe, nIm, false);

      for (let b = 0; b < nBins; b++) {
        const hm = Math.exp(Math.min(6, Math.max(-10, filt[b * T_fr + t])));
        const rawHp = filt[(nBins + b) * T_fr + t];
        const hp = boundedPhase ? Math.PI * Math.tanh(rawHp) : rawHp;
        const nm = Math.exp(Math.min(6, Math.max(-10, filt[(2 * nBins + b) * T_fr + t])));
        const hcRe = hm * Math.cos(hp), hcIm = hm * Math.sin(hp);
        oRe[b] = (hcRe * hRe[b] - hcIm * hIm[b]) + nm * nRe[b];
        oIm[b] = (hcRe * hIm[b] + hcIm * hRe[b]) + nm * nIm[b];
      }
      for (let b = 1; b < nBins - 1; b++) { oRe[nFft - b] = oRe[b]; oIm[nFft - b] = -oIm[b]; }
      fftRadix2(oRe, oIm, true);
      const off = t * hop;
      for (let k = 0; k < nFft; k++) {
        const w = this.hann[k]; y[off + k] += oRe[k] * w; wSq[off + k] += w * w;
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
