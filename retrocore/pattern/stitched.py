"""クロスステッチのマス目から「刺したように見える見本画像」を描く（売り場の商品画像用）。

マス目（`stitch.py` の番号の配列と色）をそのまま使い、1 目ずつを布の目（アイーダの布）の上の×の糸として描く。
目の数・形・色はマス目と同じで、足したり変えたりしない（売り場の決まり「完成した図案の模様・大きさ・色をそのまま表す」に合わせる）。
布の目の質感・糸のより・影・刺しゅう枠の絵は、すべてこのプログラムで計算して描く（AI も、ほかの人の画像・素材も使わない）。

- `hoop`: 円い木の刺しゅう枠（上に留め金）の中に、図を真ん中に置く。枠の外は薄い色の背景と枠の影
- `plain`: 枠なし。図が画像いっぱいになるように 1 目を大きくした拡大

出すファイル（`<出力名>` の後ろ）: `_stitched_hoop.png`・`_stitched_plain.png`（RGB。一辺 `size` 画素の正方形）。

CLI とブラウザ版（Pyodide）で同じバイトになるように:
- 計算は float64 の足し算・引き算・掛け算・割り算・平方根・切り捨てだけにする（sin・exp などは処理系で値が違うことがあるので使わない）
- 乱れ（布の目・糸の明るさのむら）は乱数を使わず、位置から決まる整数のハッシュ（uint32）で作る（いつも同じ）
- 描くのは NumPy だけ（Pillow の描画は版で縁のぼかし方が違うことがあるので使わない。Pillow は PNG に書くだけ）
- 大きな配列を一度に作らないように、行の帯ごとに描く。番号の配列は `np.intp`
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image

from .convert import PatternError

FRAMES = {"hoop": "刺しゅう枠に入れる", "plain": "枠なし（拡大）"}
CHOICES = {"hoop": ("hoop",), "plain": ("plain",), "both": ("hoop", "plain")}
DEFAULT_CHOICE = "hoop"
DEFAULT_SIZE = 2000          # 一辺の画素（売り場の商品画像は一辺 2000 画素ほどが勧められている）
SIZE_RANGE = (600, 4000)
CELL_RANGE = {"hoop": (4, 48), "plain": (4, 64)}   # 1 目の画素の範囲
BAND = 128                   # 一度に描く行の数
BACKGROUND = (236, 232, 225)  # 枠の外の背景（明るい灰色がかった生成り）
WOOD = (210, 168, 112)       # 刺しゅう枠の木
METAL = (178, 176, 168)      # 留め金
NOTE = "刺した写真ではなく、マス目の図から描いた見本です（目の数・形・色はマス目と同じ）。"


def file_suffix(frame: str) -> str:
    return f"_stitched_{frame}.png"


def parse_choice(text) -> tuple[str, ...]:
    key = str(text).strip().lower()
    if key not in CHOICES:
        raise PatternError(f"見本画像の形は {'・'.join(CHOICES)} から選んでください（今は {text!r}）")
    return CHOICES[key]


def validate_size(size: int):
    if not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
        raise PatternError(f"見本画像の大きさは {SIZE_RANGE[0]}〜{SIZE_RANGE[1]} 画素にしてください（今は {size}）")


# ---- 小さな道具 ----

def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def _frac(x):
    return x - np.floor(x)


def _hash01(a, b, seed: int) -> np.ndarray:
    """整数の位置 (a, b)（0 以上）から 0 以上 1 未満の値。uint32 の掛け算は桁あふれで回る（どの処理系でも同じ）。"""
    h = (np.asarray(a).astype(np.uint32) * np.uint32(0x9E3779B1)) ^ (np.asarray(b).astype(np.uint32) * np.uint32(0x85EBCA77))
    h = h ^ np.uint32(seed)
    h = h ^ (h >> np.uint32(15))
    h = h * np.uint32(0x2C1B3C6D)
    h = h ^ (h >> np.uint32(12))
    h = h * np.uint32(0x297A2D39)
    h = h ^ (h >> np.uint32(15))
    return (h >> np.uint32(8)).astype(np.float64) / 16777216.0


# ---- 1 目の絵（色ごと） ----

def _leg(u, v, c: int, slash: bool, widen: float = 0.0):
    """×の片方の糸。slash=False は左上→右下（下の糸）、True は左下→右上（上の糸）。
    (不透明さ, 太さの中での高さ 0〜1, 糸に沿った位置 0〜1, 糸を横切る位置)。"""
    if slash:
        across = (u + v - 1.0) / np.sqrt(2.0)
        along = (u - v + 1.0) / 2.0
    else:
        across = (u - v) / np.sqrt(2.0)
        along = (u + v) / 2.0
    d = np.abs(across)
    end = np.minimum(along, 1.0 - along)
    hw = 0.22 * (0.45 + 0.55 * _clip01(end / 0.22)) + widen     # 穴に入る両端は細く
    alpha = _clip01((hw - d) * c + 0.5)
    t = d / hw
    height = _clip01(1.0 - t * t)
    return alpha, height, along, across


def cell_tiles(palette, c: int) -> np.ndarray:
    """色の番号ごとの 1 目の絵（float64、形は (色の数, c, c, 3)）。番号 0 は布だけ、1 からは布の上の×の糸。"""
    centers = (np.arange(c, dtype=np.float64) + 0.5) / c
    v = centers[:, None] + np.zeros((1, c))
    u = centers[None, :] + np.zeros((c, 1))

    # 布の目（アイーダ）: 四隅に穴、目の中は少し盛り上がり、細かい織り目
    du = np.minimum(u, 1.0 - u)
    dv = np.minimum(v, 1.0 - v)
    hole = _clip01((0.115 - np.sqrt(du * du + dv * dv)) * c + 0.5)
    dome = _clip01(np.minimum(du, dv) / 0.2)
    weave = (np.floor(u * 4.0) + np.floor(v * 4.0)) % 2.0
    fab_shade = (0.86 + 0.10 * dome + 0.035 * weave) * (1.0 - hole) + 0.58 * hole
    fab_light = 10.0 * dome * (1.0 - hole)

    # 糸の影（右下にずらした太めの糸）
    sh_b, _, _, _ = _leg(u - 0.05, v - 0.05, c, False, 0.03)
    sh_t, _, _, _ = _leg(u - 0.05, v - 0.05, c, True, 0.03)
    shadow = np.maximum(sh_b, sh_t)
    top_shadow, _, _, _ = _leg(u - 0.04, v - 0.04, c, True, 0.04)

    legs = []
    for slash in (False, True):
        alpha, height, along, across = _leg(u, v, c, slash)
        twist = np.abs(_frac(along * 4.0 + across * 6.0) - 0.5) * 2.0      # 2 本どりの糸のより
        groove = _clip01(1.0 - np.abs(across) / 0.035)                       # 2 本の糸の間の筋
        shade = (0.58 + 0.42 * np.sqrt(height)) * (0.90 + 0.10 * twist) * (1.0 - 0.08 * groove)
        light = 255.0 * 0.20 * height * height * height * twist
        legs.append((alpha, shade, light))

    pal = np.asarray(palette, dtype=np.float64)
    fabric = pal[0][None, None, :] * fab_shade[:, :, None] + fab_light[:, :, None]
    tiles = np.empty((len(pal), c, c, 3), dtype=np.float64)
    tiles[0] = fabric
    for k in range(1, len(pal)):
        col = pal[k][None, None, :]
        out = fabric * (1.0 - 0.38 * shadow[:, :, None])
        (ab, sb, lb), (at, st_, lt) = legs
        thread_b = np.minimum(col * sb[:, :, None] + lb[:, :, None], 255.0)
        out = out * (1.0 - ab[:, :, None]) + thread_b * ab[:, :, None]
        out = out * (1.0 - 0.25 * top_shadow[:, :, None])
        thread_t = np.minimum(col * st_[:, :, None] + lt[:, :, None], 255.0)
        out = out * (1.0 - at[:, :, None]) + thread_t * at[:, :, None]
        tiles[k] = out
    return tiles


# ---- 置き方 ----

def _hoop_geometry(size: int) -> dict:
    s = float(size)
    g = {"cx": s / 2.0, "cy": s * 0.525, "ro": s * 0.425, "w1": s * 0.03, "w2": s * 0.012}
    g["ri"] = g["ro"] - g["w1"]          # 外の輪の内側 ＝ 内の輪の外側
    g["rf"] = g["ri"] - g["w2"]          # 内の輪の内側（布が見える所）
    return g


def cell_size(index: np.ndarray, frame: str, size: int) -> int:
    """1 目の画素。枠ありは、刺す目のいちばん遠い角が枠の内側の 86 % に入る大きさ。枠なしは図が画像の 90 % に入る大きさ。"""
    th, tw = index.shape
    lo, hi = CELL_RANGE[frame]
    if frame == "hoop":
        ys, xs = np.nonzero(index)
        if len(xs):
            fx = np.abs(xs.astype(np.float64) + 0.5 - tw / 2.0) + 0.5
            fy = np.abs(ys.astype(np.float64) + 0.5 - th / 2.0) + 0.5
            reach = float(np.sqrt(np.max(fx * fx + fy * fy)))
        else:
            reach = max(tw, th) / 2.0
        c = int(np.floor(0.86 * _hoop_geometry(size)["rf"] / reach))
    else:
        c = int(np.floor(0.9 * size / max(tw, th)))
    return max(lo, min(hi, c))


def _ring(d, rin, rout, dx, dy, size: int, depth: float):
    """木の輪（不透明さ, 色の掛け算, 足す明るさ）。左上から光が当たる。"""
    alpha = _clip01(d - rin + 0.5) * _clip01(rout - d + 0.5)
    t = _clip01((d - rin) / (rout - rin))
    prof = 1.0 - (2.0 * t - 1.0) * (2.0 * t - 1.0)
    inv = 1.0 / np.maximum(d, 1.0)
    light = -(dx + dy) * inv / np.sqrt(2.0)
    grain = np.abs(_frac(d / (0.0045 * size) + dx * inv * 1.7 + dy * inv * 0.9) - 0.5) * 2.0
    shade = (0.70 + 0.30 * prof + 0.10 * light) * (0.95 + 0.07 * grain) * depth
    add = 255.0 * 0.10 * prof * prof * prof * prof
    return alpha, shade, add


def _box(x, y, x0, x1, y0, y1):
    return _clip01(x - x0 + 0.5) * _clip01(x1 - x + 0.5) * _clip01(y - y0 + 0.5) * _clip01(y1 - y + 0.5)


def _blend(out, alpha, color):
    a = alpha[:, :, None]
    return out * (1.0 - a) + color * a


def render(index: np.ndarray, palette, frame: str, size: int = DEFAULT_SIZE) -> tuple[np.ndarray, int]:
    """(RGB の uint8 の配列 size × size, 1 目の画素)。index はマス目の番号（0 は刺さない ＝ 布）、palette[0] は布の色。"""
    if frame not in FRAMES:
        raise PatternError(f"知らない見本画像の形です: {frame}（{'・'.join(FRAMES)} から選ぶ）")
    validate_size(size)
    index = np.asarray(index, dtype=np.intp)
    th, tw = index.shape
    c = cell_size(index, frame, size)
    tiles = cell_tiles(palette, c)
    ox = (size - tw * c) // 2
    oy = (size - th * c) // 2
    if frame == "hoop":
        g = _hoop_geometry(size)
        oy = int(np.floor(g["cy"] - th * c / 2.0))
    s = float(size)
    wood = np.asarray(WOOD, dtype=np.float64)
    metal = np.asarray(METAL, dtype=np.float64)
    bg = np.asarray(BACKGROUND, dtype=np.float64)
    off = 1 << 20   # ハッシュに渡す位置を 0 以上にする
    out_img = np.empty((size, size, 3), dtype=np.uint8)
    xx = np.arange(size, dtype=np.intp)[None, :]
    gx = (xx - ox) // c
    lx = (xx - ox) % c
    in_x = (gx >= 0) & (gx < tw)
    gx_c = np.clip(gx, 0, tw - 1)
    for y0 in range(0, size, BAND):
        y1 = min(size, y0 + BAND)
        yy = np.arange(y0, y1, dtype=np.intp)[:, None]
        gy = (yy - oy) // c
        ly = (yy - oy) % c
        inside = in_x & (gy >= 0) & (gy < th)
        k = np.where(inside, index[np.clip(gy, 0, th - 1), gx_c], 0)
        rgb = tiles[k, ly, lx]
        # 目ごとのむら（布と糸の明るさ ±2 %）。画素ごとのむらは入れない（PNG が大きくなるため）
        jitter = (_hash01(gx + off, gy + off, 0x51ED) - 0.5) * 0.04
        rgb = rgb * (1.0 + jitter)[:, :, None]
        if frame == "hoop":
            fx = xx.astype(np.float64) + 0.5
            fy = yy.astype(np.float64) + 0.5
            dx = fx - g["cx"]
            dy = fy - g["cy"]
            d = np.sqrt(dx * dx + dy * dy)
            # 枠のそばの布は少し暗い（枠の影）
            vig = _clip01((d - (g["rf"] - 0.05 * s)) / (0.05 * s))
            rgb = rgb * (1.0 - 0.22 * vig * vig)[:, :, None]
            # 背景と枠の影（右下にずらしたぼけた輪）
            sx = dx - 0.010 * s
            sy = dy - 0.016 * s
            ds = np.sqrt(sx * sx + sy * sy)
            shadow = _clip01((g["ro"] + 0.035 * s - ds) / (0.035 * s))
            back = bg[None, None, :] * (1.0 - 0.28 * shadow * shadow)[:, :, None]
            img = _blend(back, _clip01(g["ri"] - d + 0.5), rgb)
            # 内の輪（奥にあるので少し暗い）
            a, sh, add = _ring(d, g["rf"], g["ri"], dx, dy, size, 0.86)
            img = _blend(img, a, wood[None, None, :] * sh[:, :, None] + add[:, :, None])
            # 外の輪（上の留め金の所で切れている）
            a, sh, add = _ring(d, g["ri"], g["ro"], dx, dy, size, 1.0)
            gap = 0.009 * s
            a = a * (1.0 - _clip01(gap - np.abs(dx) + 0.5) * (dy < 0))
            img = _blend(img, a, wood[None, None, :] * sh[:, :, None] + add[:, :, None])
            # 留め金: 輪の切れ目の両側の木の板と、横に通したねじ
            top = g["cy"] - g["ro"]
            by0, by1 = top - 0.05 * s, top + 0.6 * g["w1"]
            for x0, x1 in ((g["cx"] - 0.052 * s, g["cx"] - gap), (g["cx"] + gap, g["cx"] + 0.052 * s)):
                a = _box(fx, fy, x0, x1, by0, by1)
                if not np.any(a):
                    continue
                t = _clip01((fx - x0) / (x1 - x0))
                sh = (0.78 + 0.28 * (1.0 - (2.0 * t - 1.0) * (2.0 * t - 1.0))) * (0.96 + 0.06 * _clip01((by1 - fy) / (by1 - by0)))
                img = _blend(img, a, wood[None, None, :] * sh[:, :, None])
            sy_c, sr = top - 0.026 * s, 0.0085 * s
            a = _box(fx, fy, g["cx"] - 0.072 * s, g["cx"] + 0.072 * s, sy_c - sr, sy_c + sr)
            if np.any(a):
                t = _clip01((fy - (sy_c - sr)) / (2.0 * sr))
                sh = 0.55 + 0.55 * (1.0 - (2.0 * t - 0.7) * (2.0 * t - 0.7))
                thread = np.abs(_frac(fx / (0.004 * s)) - 0.5) * 2.0
                img = _blend(img, a, metal[None, None, :] * (sh * (0.92 + 0.08 * thread))[:, :, None])
            hx, hr = g["cx"] + 0.078 * s, 0.017 * s
            hdx, hdy = fx - hx, fy - sy_c
            hd = np.sqrt(hdx * hdx + hdy * hdy)
            a = _clip01(hr - hd + 0.5)
            if np.any(a):
                hl = _clip01(1.0 - hd / hr)
                sh = 0.62 + 0.40 * hl - 0.18 * (hdx + hdy) / (hr * np.sqrt(2.0))
                img = _blend(img, a, metal[None, None, :] * sh[:, :, None])
            rgb = img
        out_img[y0:y1] = np.floor(np.clip(rgb, 0.0, 255.0) + 0.5).astype(np.uint8)
    return out_img, c


def stitched_png(index: np.ndarray, palette, frame: str, size: int = DEFAULT_SIZE) -> tuple[bytes, int]:
    arr, c = render(index, palette, frame, size)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue(), c


def render_cells(index: np.ndarray, palette, c: int) -> np.ndarray:
    """図だけを 1 目 c 画素で描く（枠も余白もなし。RGB の uint8、形は (高さ × c, 幅 × c, 3)）。
    1 目の絵と目ごとのむらは `render()` と同じ（表紙の配色の見本に使う）。"""
    index = np.asarray(index, dtype=np.intp)
    th, tw = index.shape
    tiles = cell_tiles(palette, c)
    off = 1 << 20
    xx = np.arange(tw * c, dtype=np.intp)[None, :]
    gx, lx = xx // c, xx % c
    out = np.empty((th * c, tw * c, 3), dtype=np.uint8)
    for y0 in range(0, th * c, BAND):
        y1 = min(th * c, y0 + BAND)
        yy = np.arange(y0, y1, dtype=np.intp)[:, None]
        gy, ly = yy // c, yy % c
        rgb = tiles[index[gy, gx], ly, lx]
        jitter = (_hash01(gx + off, gy + off, 0x51ED) - 0.5) * 0.04
        rgb = rgb * (1.0 + jitter)[:, :, None]
        out[y0:y1] = np.floor(np.clip(rgb, 0.0, 255.0) + 0.5).astype(np.uint8)
    return out
