"""表紙（`--stitch-set` の `_set_cover.png`）に書く文字の形を、フォントのファイルから作る（開発の道具。アプリは使わない）。

アプリ（CLI・ブラウザ版）はフォントのファイルを読まずに、ここで作った `retrocore/pattern/cover_glyphs.json` の
文字の形（濃さ 0〜255 の小さな絵）を並べて書く。こうすると CLI とブラウザ版（Pyodide）で、フォントを描く部品の版の違いに
よらず同じバイトの画像になる。

使ったフォント（README の「表紙の文字」）: しっぽり明朝（Shippori Mincho。FONTDASU。SIL Open Font License 1.1）。
OFL のフォントで描いた絵（文字の形を含む画像）は、OFL の決まりで商品の画像にも使える。フォントのファイルそのものは
リポジトリに入れない。

    python tools/make_cover_glyphs.py --font ShipporiMincho-Regular.ttf --font-kanji ShipporiMincho-Medium.ttf

題名（title）は大文字・数字だけ。文字を足すときは `--kanji` に足して作り直す（既定は stitch_sets.json の motifs の文様の名前の漢字）。
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "retrocore" / "pattern" / "cover_glyphs.json"
LATIN_SIZES = {"title": 64, "text": 34, "small": 26}   # 名前 → 文字の大きさ（画素。2000 画素の表紙で使う大きさ）
KANJI_SIZE = 190
LATIN = "".join(chr(i) for i in range(32, 127))
TITLE = " &-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"          # 題名（大きな英字）は大文字だけ


def glyph(font: ImageFont.FreeTypeFont, ch: str) -> dict:
    """1 文字の形（ベースラインからの位置・送り幅・濃さの絵）。"""
    adv = font.getlength(ch)
    l, t, r, b = font.getbbox(ch, anchor="ls")
    entry = {"advance": round(adv, 2), "left": l, "top": t, "w": max(0, r - l), "h": max(0, b - t)}
    if entry["w"] and entry["h"]:
        img = Image.new("L", (entry["w"], entry["h"]), 0)
        ImageDraw.Draw(img).text((-l, -t), ch, font=font, fill=255, anchor="ls")
        a = np.asarray(img, dtype=np.uint8)
        entry["data"] = base64.b64encode(zlib.compress(a.tobytes(), 9)).decode("ascii")
    return entry


def build(font_path: str, kanji_font_path: str, kanji: str) -> dict:
    sets = {}
    for name, size in LATIN_SIZES.items():
        f = ImageFont.truetype(font_path, size)
        sets[name] = {"size": size, "ascent": f.getmetrics()[0], "glyphs": {ch: glyph(f, ch) for ch in (TITLE if name == "title" else LATIN)}}
    f = ImageFont.truetype(kanji_font_path, KANJI_SIZE)
    sets["kanji"] = {"size": KANJI_SIZE, "ascent": f.getmetrics()[0],
                     "glyphs": {ch: glyph(f, ch) for ch in dict.fromkeys(kanji)}}
    return {
        "note": "表紙に書く文字の形（tools/make_cover_glyphs.py で作る。直接編集しない）。濃さの絵は zlib で縮めて base64。",
        "font": {"name": "Shippori Mincho（しっぽり明朝）", "designer": "FONTDASU",
                 "copyright": "Copyright 2021 The Shippori Mincho Project Authors",
                 "license": "SIL Open Font License 1.1", "url": "https://github.com/fontdasu/ShipporiMincho"},
        "sets": sets,
    }


def default_kanji() -> str:
    from retrocore.pattern import catalog
    sets = json.loads((ROOT / "retrocore" / "pattern" / "stitch_sets.json").read_text(encoding="utf-8"))
    cat = catalog.load_catalog()
    return "".join(cat[m]["name"] for m in sets["motifs"])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--font", required=True, help="英字のフォント（.ttf・.otf）")
    p.add_argument("--font-kanji", default=None, help="漢字のフォント（既定は --font と同じ）")
    p.add_argument("--kanji", default=None, help="作る漢字（既定は stitch_sets.json の motifs の文様の名前）")
    a = p.parse_args(argv)
    data = build(a.font, a.font_kanji or a.font, a.kanji or default_kanji())
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}（{OUT.stat().st_size:,} バイト）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
