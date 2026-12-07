"""文様ごとの名前・意味・元の資料（`catalog.json`）と、説明文の下書き。

`catalog.json` の項目: `name`（日本語の名前）・`reading`・`name_en`・`region`（どこの文様か）・
`meaning`・`meaning_en`（意味。2〜3 文）・`sources`（元の資料。`title`・`rights`・`checked`（出典を確かめたか）・`note`）・
`design_note`（古い資料をなぞるのではなく、どこを自分で決めたか）。

使う文様は権利の問題が少ない物だけ（古代ギリシャ・ケルト（古代と中世初期）・イスラム幾何学・日本の一般的な和柄・ヨーロッパの織物の組織と編み物の柄）。
`checked` が false の出典は、出品の前に具体的な資料を選んで書く（説明文の下書きにも「要確認」と出る）。
"""

from __future__ import annotations

import json
from pathlib import Path

CATALOG_PATH = Path(__file__).with_name("catalog.json")


def load_catalog() -> dict:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def describe(key: str, info: dict, files: list[str], colors_hex: list[str], pixel_sizes: list[int]) -> str:
    """説明文の下書き（Markdown）。英語（Etsy などの出品用）と日本語。出典が確かめていないときは「要確認」の印を付ける。"""
    m = load_catalog()[key]
    lines = [f"# {m['name_en']} — {m['name']}", "", "## English (draft)", "",
             "A traditional pattern drawn as clean, seamless vector art.",
             "", m["meaning_en"], "",
             "What you get:",
             "- Seamless SVG tile (scales to any size) and a high-resolution PNG tile",
             f"- Pixel-art tiles at {', '.join(f'{s}x{s}' for s in pixel_sizes)} px, drawn dot by dot (not resized)",
             f"- Colors: {', '.join(colors_hex)}",
             "", "Drawn with my own program (no generative AI). Proportions and colors are my own design.", "",
             "## 日本語（下書き）", "", f"{m['name']}（{m['reading']}）。{m['region']}の文様。", "", m["meaning"], "",
             f"- つなぎ目のない SVG と高解像度の PNG・ドット絵のタイル（{'・'.join(str(s) for s in pixel_sizes)} px。縮めずにドット単位で描いた物）",
             f"- 色: {'・'.join(colors_hex)}", f"- 作図: {m['design_note']}", "", "## 元の資料", ""]
    for s in m["sources"]:
        mark = "" if s.get("checked") else "（要確認）"
        lines.append(f"- {s['title']}・{s['rights']}{mark}" + (f" — {s['note']}" if s.get("note") and not s.get("checked") else ""))
    lines += ["", "## ファイル", ""] + [f"- {f}" for f in files] + [""]
    return "\n".join(lines)
