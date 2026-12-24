"""
Zero-dependency Kokoro-compatible Chinese Frontend (Text -> Exact Kokoro Mandarin token IDs).
Loads a ~25 KB brotli lexicon built once from misaki[zh] (all 6,768 GB2312 Hanzi + vocab),
plus number normalization, common polyphone overrides, and Mandarin tone sandhi (3+3, 一, 不).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

DIGITS_ZH = "零一二三四五六七八九"

PUNCT_MAP = {
    "，": ", ", ",": ", ", "、": ", ", "；": "; ", ";": "; ", "：": ": ", ":": ": ",
    "。": ". ", ".": ". ", "…": ". ", "\n": ". ",
    "？": "? ", "?": "? ",
    "！": "! ", "!": "! ",
    " ": " ", "\t": " ", "—": ", ", "-": " ",
}


def _int_to_zh(n: int) -> str:
    if n == 0:
        return "零"
    if n < 0:
        return "负" + _int_to_zh(-n)
    if n >= 100000000:
        return "".join(DIGITS_ZH[int(c)] for c in str(n))
    units = [(10000, "万"), (1000, "千"), (100, "百"), (10, "十"), (1, "")]
    out = []
    rem = n
    need_zero = False
    for val, u in units:
        q, rem = divmod(rem, val)
        if q > 0:
            if need_zero:
                out.append("零")
                need_zero = False
            if val == 10000 and q >= 10:
                out.append(_int_to_zh(q) + u)
            elif val == 10 and q == 1 and not out:
                out.append("十")
            else:
                out.append(DIGITS_ZH[q] + u)
        elif out:
            need_zero = True
    return "".join(out)


def normalize_numbers(text: str) -> str:
    def _pct(m):
        return "百分之" + normalize_numbers(m.group(1))
    text = re.sub(r"(\d+(?:\.\d+)?)%", _pct, text)

    def _dec(m):
        a, b = m.group(1), m.group(2)
        return _int_to_zh(int(a)) + "点" + "".join(DIGITS_ZH[int(c)] for c in b)
    text = re.sub(r"(\d+)\.(\d+)", _dec, text)

    def _yr(m):
        return "".join(DIGITS_ZH[int(c)] for c in m.group(1)) + "年"
    text = re.sub(r"(\d{4})年", _yr, text)

    def _num(m):
        s = m.group(0)
        if len(s) > 6 or (len(s) > 1 and s.startswith("0")):
            return "".join(DIGITS_ZH[int(c)] for c in s)
        return _int_to_zh(int(s))
    text = re.sub(r"\d+", _num, text)
    return text.replace("MB", "兆").replace("KB", "千字节").replace("AI", "人工智能")


class ChineseFrontend:
    """Standalone zero-dependency Chinese -> Kokoro token IDs frontend."""

    def __init__(self, lexicon_path: Optional[str] = None):
        if lexicon_path and os.path.isfile(lexicon_path):
            p = Path(lexicon_path)
        else:
            p = Path(__file__).resolve().parent.parent / "models" / "zh_lexicon.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.vocab: Dict[str, int] = data["vocab"]
            self.chars: Dict[str, str] = data["chars"]
            self.words: Dict[str, str] = data.get("words", {})
        else:
            self.vocab, self.chars, self.words = {}, {}, {}

    def text_to_phonemes(self, text: str) -> str:
        text = normalize_numbers(text)
        n = len(text)
        syllables: List[tuple[str, Optional[str]]] = []
        i = 0
        while i < n:
            matched = False
            for wl in (4, 3, 2):
                if i + wl <= n:
                    sub = text[i : i + wl]
                    if sub in self.words:
                        syllables.append((sub, self.words[sub]))
                        i += wl
                        matched = True
                        break
            if matched:
                continue
            ch = text[i]
            if ch in PUNCT_MAP:
                syllables.append((ch, None))
            elif ch in self.chars:
                syllables.append((ch, self.chars[ch]))
            i += 1

        # Apply Mandarin tone sandhi on single-char entries (3+3 -> 2+3, 不+4 -> 2, 一+4 -> 2 / 一+123 -> 4)
        res = list(syllables)
        for idx in range(len(res) - 1):
            ch, ps = res[idx]
            nch, nps = res[idx + 1]
            if ps is None or nps is None or len(ch) != 1:
                continue
            if not ps or not ps[-1].isdigit():
                continue
            # Find first tone digit of next token
            m_next = re.search(r"[1-5]", nps)
            if not m_next:
                continue
            t1 = int(ps[-1])
            t2 = int(m_next.group(0))
            if ch == "不" and t2 == 4:
                res[idx] = (ch, ps[:-1] + "2")
            elif ch == "一" and t1 == 1:
                if t2 == 4:
                    res[idx] = (ch, ps[:-1] + "2")
                elif t2 in (1, 2, 3):
                    res[idx] = (ch, ps[:-1] + "4")
            elif t1 == 3 and t2 == 3:
                res[idx] = (ch, ps[:-1] + "2")

        out = []
        for ch, ps in res:
            if ps is None:
                out.append(PUNCT_MAP[ch])
            else:
                out.append(ps)
        return "".join(out).strip()

    def phonemes_to_ids(self, ps: str) -> List[int]:
        ids = [0]
        for ch in ps:
            if ch in self.vocab:
                ids.append(self.vocab[ch])
        ids.append(0)
        return ids

    def text_to_ids(self, text: str) -> List[int]:
        return self.phonemes_to_ids(self.text_to_phonemes(text))
