"""文様の絵を作る: SVG・高解像度の PNG・ドット絵のタイル（インデックスカラーの PNG）・並べた見本の画像。

- SVG: 1 枚のタイル（`svg_tile()`。そのまま並べるとつながる）と、`<pattern>` で並べた見本（`svg_sheet()`）。
  図形はタイルの外まで描いてあり、タイルの四角（SVG の表示範囲・pattern の範囲）で切り取る
- 高解像度の PNG（`raster_tile()`）: 同じ図形を Pillow で 4 倍の大きさに描いてから縮める（なめらかな縁）。
  タイルの幅・高さを整数の画素にそろえるので、縦横の比が無理数の文様（麻の葉）はわずかに（1 画素未満）縦に伸び縮みする
- ドット絵のタイル: 番号の配列をインデックスカラーの PNG にする（`indexed_png()`）。色は地・柄の 2 色
- 並べた見本（`sample_sheet()`）: ドット絵のタイルを並べて拡大した物と、高解像度のタイルを 2 × 2 に並べて縮めた物を 1 枚に
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageDraw

SUPERSAMPLE = 4


def _hex(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def _f(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _bbox(p):
    kind = p[0]
    if kind == "rect":
        return p[1], p[2], p[1] + p[3], p[2] + p[4]
    if kind == "circle":
        return p[1] - p[3], p[2] - p[3], p[1] + p[3], p[2] + p[3]
    if kind == "poly":
        xs, ys = [q[0] for q in p[1]], [q[1] for q in p[1]]
        return min(xs), min(ys), max(xs), max(ys)
    w = p[5] / 2
    return min(p[1], p[3]) - w, min(p[2], p[4]) - w, max(p[1], p[3]) + w, max(p[2], p[4]) + w


def visible(prims, width: float, height: float) -> list:
    """タイルの四角にかかる図形だけを残す（描く順はそのまま。外の図形は描いても見えない）。"""
    out = []
    for p in prims:
        x0, y0, x1, y1 = _bbox(p)
        if x1 > 0 and y1 > 0 and x0 < width and y0 < height:
            out.append(p)
    return out


def _svg_prims(prims, colors) -> list[str]:
    """図形を SVG の要素にする。続けて並んだ同じ色の四角は 1 つの path にまとめる
    （別々の rect だと、となり合う辺に表示のときのなめらかにする処理で細い線が見えることがある）。"""
    out = []
    run: list = []

    def flush():
        if run:
            d = "".join(f"M{_f(p[1])} {_f(p[2])}h{_f(p[3])}v{_f(p[4])}h{_f(-p[3])}z" for p in run)
            out.append(f'<path d="{d}" fill="{_hex(colors[run[0][-1]])}"/>')
            run.clear()

    for p in prims:
        kind, c = p[0], _hex(colors[p[-1]])
        if kind == "rect":
            if run and run[0][-1] != p[-1]:
                flush()
            run.append(p)
            continue
        flush()
        if kind == "circle":
            out.append(f'<circle cx="{_f(p[1])}" cy="{_f(p[2])}" r="{_f(p[3])}" fill="{c}"/>')
        elif kind == "poly":
            pts = " ".join(f"{_f(x)},{_f(y)}" for x, y in p[1])
            out.append(f'<polygon points="{pts}" fill="{c}"/>')
        elif kind == "line":
            out.append(f'<line x1="{_f(p[1])}" y1="{_f(p[2])}" x2="{_f(p[3])}" y2="{_f(p[4])}" stroke="{c}" '
                       f'stroke-width="{_f(p[5])}" stroke-linecap="round"/>')
        else:
            raise ValueError(f"知らない図形です: {kind}")
    flush()
    return out


def svg_tile(width: float, height: float, prims, colors, title: str = "") -> str:
    """1 枚のタイルの SVG。表示範囲（viewBox）の外は描かれないので、そのまま並べるとつながる。"""
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{_f(width)}" height="{_f(height)}" '
            f'viewBox="0 0 {_f(width)} {_f(height)}">']
    if title:
        head.append(f"<title>{title}</title>")
    head.append(f'<rect width="{_f(width)}" height="{_f(height)}" fill="{_hex(colors[0])}"/>')
    return "\n".join(head + _svg_prims(visible(prims, width, height), colors) + ["</svg>", ""])


def svg_sheet(width: float, height: float, prims, colors, nx: int = 4, ny: int = 4, title: str = "",
              pattern_id: str = "tile") -> str:
    """タイルを `<pattern>` で nx × ny に並べた見本の SVG（つなぎ目を目で確かめる用）。"""
    W, H = width * nx, height * ny
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{_f(W)}" height="{_f(H)}" viewBox="0 0 {_f(W)} {_f(H)}">']
    if title:
        out.append(f"<title>{title}</title>")
    out.append(f'<defs><pattern id="{pattern_id}" patternUnits="userSpaceOnUse" width="{_f(width)}" height="{_f(height)}">')
    out.append(f'<rect width="{_f(width)}" height="{_f(height)}" fill="{_hex(colors[0])}"/>')
    out += _svg_prims(visible(prims, width, height), colors)
    out += ["</pattern></defs>", f'<rect width="{_f(W)}" height="{_f(H)}" fill="url(#{pattern_id})"/>', "</svg>", ""]
    return "\n".join(out)


def raster_size(width: float, height: float, png_width: int) -> tuple[int, int]:
    return int(png_width), max(1, int(round(height * png_width / width)))


def raster_tile(width: float, height: float, prims, colors, png_width: int) -> np.ndarray:
    """高解像度のタイル（RGB の uint8）。タイルの幅を png_width 画素にする。"""
    W, H = raster_size(width, height, png_width)
    k = SUPERSAMPLE
    sx, sy = W * k / width, H * k / height
    img = Image.new("RGB", (W * k, H * k), tuple(int(v) for v in colors[0]))
    draw = ImageDraw.Draw(img)
    for p in visible(prims, width, height):
        kind, c = p[0], tuple(int(v) for v in colors[p[-1]])
        if kind == "rect":
            x0, y0 = p[1] * sx, p[2] * sy
            draw.rectangle([x0, y0, x0 + p[3] * sx - 1, y0 + p[4] * sy - 1], fill=c)
        elif kind == "circle":
            cx, cy, r = p[1] * sx, p[2] * sy, p[3]
            draw.ellipse([cx - r * sx, cy - r * sy, cx + r * sx, cy + r * sy], fill=c)
        elif kind == "poly":
            draw.polygon([(x * sx, y * sy) for x, y in p[1]], fill=c)
        elif kind == "line":
            x0, y0, x1, y1 = p[1] * sx, p[2] * sy, p[3] * sx, p[4] * sy
            w = p[5] * sx
            draw.line([(x0, y0), (x1, y1)], fill=c, width=max(1, int(round(w))))
            for x, y in ((x0, y0), (x1, y1)):          # 端を丸くする（線と線のつなぎ目に隙間を作らない）
                draw.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=c)
    small = img.resize((W, H), Image.BOX)
    return np.asarray(small, dtype=np.uint8)


def encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def indexed_png(index: np.ndarray, colors) -> bytes:
    """番号の配列（uint8）を、colors の色のインデックスカラーの PNG にする。"""
    img = Image.fromarray(np.ascontiguousarray(index, dtype=np.uint8), mode="P")
    flat = [int(v) for c in colors for v in c]
    img.putpalette(flat + [0] * (768 - len(flat)))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def to_rgb(index: np.ndarray, colors) -> np.ndarray:
    return np.asarray(colors, dtype=np.uint8)[index]


PANEL = 192
GAP = 8


def sample_sheet(pixel_tiles: dict[int, np.ndarray], hires: np.ndarray, colors) -> np.ndarray:
    """並べた見本（RGB）。左から、ドット絵のタイル（大きさの順。1 マス 192 × 192 になるまで並べ、整数倍で拡大）と、
    高解像度のタイルを 2 × 2 に並べて 192 画素に縮めた物。つなぎ目が合っているかを目で見る用。"""
    panels = []
    for size in sorted(pixel_tiles):
        rgb = to_rgb(pixel_tiles[size], colors)
        n = max(1, PANEL // (size * 2))          # 2 倍に拡大して 192 に収まる数だけ並べる
        tiled = np.tile(rgb, (n, n, 1))
        scale = max(1, PANEL // tiled.shape[0])
        tiled = np.repeat(np.repeat(tiled, scale, axis=0), scale, axis=1)
        panels.append(tiled)
    big = np.tile(hires, (2, 2, 1))
    h = max(1, int(round(PANEL * big.shape[0] / big.shape[1])))
    panels.append(np.asarray(Image.fromarray(big).resize((PANEL, h), Image.LANCZOS), dtype=np.uint8))
    height = max(p.shape[0] for p in panels) + 2 * GAP
    width = sum(p.shape[1] for p in panels) + GAP * (len(panels) + 1)
    out = np.full((height, width, 3), 255, np.uint8)
    x = GAP
    for p in panels:
        out[GAP:GAP + p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + GAP
    return out
