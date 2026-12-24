"""
Build ultra-compact Kokoro-compatible Chinese lexicon (~25 KB brotli) from misaki[zh] + Kokoro vocab.
Contains:
- vocab: Kokoro token char -> int ID (only ~171 entries)
- chars: 6,768 GB2312 Hanzi -> exact Kokoro Mandarin phoneme string
- words: common polyphone words -> exact Kokoro Mandarin phoneme string
"""

from __future__ import annotations

import json
from pathlib import Path
from kokoro import KModel, KPipeline

POLYPHONE_LIST = [
    "银行", "行业", "行列", "行动", "行走", "不行", "重要", "重点", "重新", "重复", "重庆",
    "音乐", "乐器", "快乐", "长度", "长短", "成长", "长大", "校长", "应该", "应用", "答应",
    "觉得", "睡觉", "便宜", "方便", "因为", "为什么", "什么", "了解", "完了", "好了", "知道",
    "可以", "所以", "但是", "还是", "归还", "发现", "头发", "地方", "慢慢地", "模型", "语音",
    "合成", "速度", "数据", "数学", "数字", "计算", "时间", "处理", "到处", "软件", "硬件",
    "系统", "浏览器", "开源", "人工智能", "互联网", "电脑", "手机", "天气", "今天", "明天",
    "中国", "北京", "上海", "已经", "如果", "没有", "不要", "一个", "一样", "一直", "一起",
    "一般", "一定", "一些", "一切", "不仅", "不过", "不同", "不能", "不会", "不用", "不错",
]


def main():
    out_path = Path(__file__).resolve().parent.parent / "models" / "zh_lexicon.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    repo_id = "hexgrad/Kokoro-82M-v1.1-zh"
    kmodel = KModel(repo_id=repo_id).cpu().eval()
    pipe = KPipeline(lang_code="z", repo_id=repo_id, model=kmodel)

    chars_list = []
    for b1 in range(0xB0, 0xF8):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode("gb2312")
                if "\u4e00" <= ch <= "\u9fff":
                    chars_list.append(ch)
            except UnicodeDecodeError:
                pass
    for ch in "嗯哦喔呗嘛呢啦呀哇哟哈嘻嘿啰":
        if ch not in chars_list:
            chars_list.append(ch)

    chars_map = {}
    for ch in chars_list:
        ps, _ = pipe.g2p(ch)
        if ps:
            chars_map[ch] = ps.strip()

    words_map = {}
    for w in POLYPHONE_LIST:
        ps, _ = pipe.g2p(w)
        if ps:
            words_map[w] = ps.strip()

    payload = {
        "vocab": kmodel.vocab,
        "chars": chars_map,
        "words": words_map,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    raw = out_path.stat().st_size
    print(f"Saved {len(chars_map)} chars + {len(words_map)} words + {len(kmodel.vocab)} vocab to {out_path} ({raw/1024:.1f} KB raw)")
    try:
        import brotli
        comp = len(brotli.compress(out_path.read_bytes(), quality=11))
        print(f"Brotli-11 size: {comp/1024:.1f} KB")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
