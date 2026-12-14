"""マス目（`stitch.py` の番号の配列。1 目 ＝ 1 粒）から、ビーズ織りの図案を作る。

ビーズ織りの 3 つの編み方:

- loom（織機）: 粒は縦横にそろって並ぶ。行は左から右へ読む。
- brick（ブリック）: 行ごとに半粒ずつ右へずれる（奇数行がずれる）。行は往復して読む。
- peyote（ペヨーテ。偶数目のフラット）: 列ごとに半粒ずつ下へずれる（奇数列がずれる）。編む 1 段は、同じ高さに並ぶ
  1 列おきの粒。1 段目と 2 段目は最初にまとめて通す。段は往復して読む。

ビーズ織りには布が無いので、刺さない所（番号 0）は地の色の粒にする。円の形で作ると角も地の粒になるので、
ビーズでは `--shape square` が向く。粒の数をそのまま使うので、ずれの分だけ絵の縦横の比は少し変わる。

出すファイル（`<出力名>` の後ろ）: `_beads_<編み方>.png`（粒を並べた図）・`_beads_<編み方>.txt`（英語の文字の図案。
1 段ごとに「色の記号 × 粒の数」を並べる）。32 ビット（Pyodide）でも動くよう、数えるのは `np.count_nonzero` だけ。
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

from .convert import PatternError

KINDS = {"loom": "織機", "brick": "ブリック", "peyote": "ペヨーテ"}
CHOICES = {"loom": ("loom",), "brick": ("brick",), "peyote": ("peyote",), "all": ("loom", "brick", "peyote")}
BEAD_PX = {"loom": (10, 12), "brick": (12, 10), "peyote": (10, 12)}   # 1 粒の幅・高さ（画素）
MAX_CHART_PX = 6000
NOTE = ("ビーズの色は糸の目安の色です。ビーズのメーカーの色見本で近い色を選んでください。"
        "ずれの分だけ、絵の縦横の比は少し変わります。")


def parse_choice(text) -> tuple[str, ...]:
    """'loom'・'brick,peyote'・'all' → 編み方の並び（重なりは 1 つに）。"""
    out: list[str] = []
    for part in str(text).replace("、", ",").split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in CHOICES:
            raise PatternError(f"ビーズの編み方は {'・'.join(CHOICES)} から選んでください（今は {part!r}）")
        out += [k for k in CHOICES[key] if k not in out]
    if not out:
        raise PatternError("ビーズの編み方を書いてください（loom・brick・peyote・all）")
    return tuple(out)


def labels(n: int) -> list[str]:
    """色の記号。0 番（地）が A、1 番が B …（26 色を超えたら AA, AB …）。"""
    abc = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return [abc[i] if i < 26 else abc[i // 26 - 1] + abc[i % 26] for i in range(n)]


def rows_of(index: np.ndarray, kind: str) -> list[tuple[str, list[int]]]:
    """編む順の段（名前, 粒の番号の並び）。並びは読む向きのまま（往復の編み方は段ごとに向きが変わる）。"""
    h, w = index.shape
    rows: list[tuple[str, list[int]]] = []
    if kind == "loom":
        for y in range(h):
            rows.append((f"Row {y + 1}", [int(v) for v in index[y]]))
    elif kind == "brick":
        for y in range(h):
            seq = [int(v) for v in index[y]]
            rows.append((f"Row {y + 1}", seq if y % 2 == 0 else seq[::-1]))
    elif kind == "peyote":
        # 高さ k（偶数列の k 行目）と k + 0.5（奇数列の k 行目）が、それぞれ 1 段
        halves = []
        for y in range(h):
            halves.append([(x, int(index[y, x])) for x in range(0, w, 2)])
            halves.append([(x, int(index[y, x])) for x in range(1, w, 2)])
        first = sorted(halves[0] + halves[1])
        rows.append(("Rows 1&2", [v for _, v in first]))
        for n, half in enumerate(halves[2:], start=3):
            seq = [v for _, v in half]
            rows.append((f"Row {n}", seq[::-1] if n % 2 == 1 else seq))   # 3 段目は右から左へ戻る
    else:
        raise PatternError(f"知らないビーズの編み方です: {kind}")
    return rows


def runs(seq: list[int]) -> list[tuple[int, int]]:
    """同じ番号の続き（番号, 数）。"""
    out: list[tuple[int, int]] = []
    for v in seq:
        if out and out[-1][0] == v:
            out[-1] = (v, out[-1][1] + 1)
        else:
            out.append((v, 1))
    return out


def word_chart(index: np.ndarray, kind: str, names: list[str], title: str) -> str:
    """英語の文字の図案。"""
    lab = labels(len(names))
    h, w = index.shape
    lines = [f"{title} - {kind} stitch bead pattern", f"Size: {w} x {h} beads", "",
             "Colors:"]
    for i, nm in enumerate(names):
        lines.append(f"  {lab[i]} = {nm} ({int(np.count_nonzero(index == i))} beads)")
    lines.append("")
    if kind == "loom":
        lines.append("Read each row from left to right, top row first.")
    elif kind == "brick":
        lines.append("Even rows are shifted half a bead to the right. Rows go back and forth, top row first.")
    else:
        lines.append("Odd columns are shifted half a bead down. Pick up Rows 1&2 together, then work back and forth.")
    lines.append("")
    for name, seq in rows_of(index, kind):
        lines.append(f"{name}: " + ", ".join(f"{c}{lab[v]}" for v, c in runs(seq)))
    return "\n".join(lines) + "\n"


def chart_rgb(index: np.ndarray, palette: list, kind: str) -> np.ndarray:
    """粒を並べた図（白い地に、色の粒と細い灰色の輪郭）。"""
    h, w = index.shape
    bw, bh = BEAD_PX[kind]
    width = w * bw + (bw // 2 if kind == "brick" else 0) + 2
    height = h * bh + (bh // 2 if kind == "peyote" else 0) + 2
    if max(width, height) > MAX_CHART_PX:
        raise PatternError(f"ビーズの図が大きすぎます（{width} × {height} 画素。{MAX_CHART_PX} 画素まで）")
    img = Image.new("RGB", (width, height), (255, 255, 255))
    d = ImageDraw.Draw(img)
    for y in range(h):
        for x in range(w):
            x0 = 1 + x * bw + (bw // 2 if kind == "brick" and y % 2 == 1 else 0)
            y0 = 1 + y * bh + (bh // 2 if kind == "peyote" and x % 2 == 1 else 0)
            d.rounded_rectangle((x0, y0, x0 + bw - 1, y0 + bh - 1), radius=2,
                                fill=tuple(palette[int(index[y, x])]), outline=(150, 150, 150))
    return np.asarray(img)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def make_beads(index: np.ndarray, palette: list, names: list[str], kinds: tuple[str, ...], title: str
               ) -> tuple[dict, dict]:
    """(ファイル（出力名の後ろ → 中身）, 記録)。palette と names は番号 0（地）から。"""
    files: dict = {}
    record: dict = {"kinds": list(kinds), "note": NOTE, "labels": dict(zip(labels(len(names)), names))}
    h, w = index.shape
    counts = {labels(len(names))[i]: int(np.count_nonzero(index == i)) for i in range(len(names))}
    for kind in kinds:
        files[f"_beads_{kind}.png"] = _png(chart_rgb(index, palette, kind))
        files[f"_beads_{kind}.txt"] = word_chart(index, kind, names, title).encode("utf-8")
        record[kind] = {"beads": [w, h], "rows": len(rows_of(index, kind)), "bead_px": list(BEAD_PX[kind])}
    record["counts"] = counts
    return files, record
