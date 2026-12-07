"""文様ごとの形。1 つの文様から、ベクター用の図形の一覧と、ドット単位で直接描くドット絵のタイルの 2 つを作る。

**色の番号**: 0 は地（背景）、1 は柄（線・模様）。実際の色は `convert.py` で決める。

**ベクター**（`vector(width, line, density, reps)`）: タイルの大きさ（幅 `width`・高さ）と、描く順の図形の一覧を返す。
図形はタイルの外まではみ出して並べてあり（となりのタイルの分も描く）、タイルの四角で切り取ればそのままつながる。
図形は 4 種類（座標はタイルの左上を 0 とした単位。SVG ではそのまま px）:
- `("rect", x, y, w, h, c)` 四角・`("circle", cx, cy, r, c)` 円・`("poly", [(x, y), ...], c)` 多角形・
  `("line", x0, y0, x1, y1, w, c)` 線（太さ w。端は丸い）
`reps` は確かめ用で、同じ格子のまま reps × reps 回分の広さの図形を返す。

**ドット絵**（`pixel(size, dot_line, density, reps)`）: size × size のタイルを、縮めるのではなくドット単位で直接描く
（番号の配列。uint8）。`reps` は確かめ用で、同じ格子のまま size × reps の広さを描く（`reps=2` の絵は、
`reps=1` のタイルを 2 × 2 に並べた物と同じになるはず。テストでつなぎ目を確かめるのに使う）。
- 地と柄のどちらかで塗り分ける文様（市松・メアンダー・青海波・七宝）は、ドットの中心で形の内か外かを決める
- 線の文様（麻の葉）は、整数の格子の上に、ドット絵で崩れない傾き（1:2・2:1・縦・横）の線を引く

文様を足すときは `Motif` を 1 つ作って `MOTIFS` に足し、`catalog.json` に名前・意味・元の資料を書く。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

BG, FG = 0, 1


class MotifError(ValueError):
    """設定がこの文様に合わないとき（ドット絵の大きさが割り切れないなど）。"""


@dataclass(frozen=True)
class Motif:
    key: str
    vector: Callable[..., tuple[float, float, list]]
    pixel: Callable[..., np.ndarray]
    default_density: int
    default_line: float | None          # ベクターの線の太さ（タイルの幅に対する %）。線を使わない文様は None
    density_help: str
    pixel_step: int                     # ドット絵の大きさは pixel_step × 密度 で割り切れること（密度が輪の数のときは 1 として数える）
    density_is_count: bool = False      # 密度が「くり返す回数」でなく「輪の数」など（ドット絵の割り切れの計算に使わない）
    min_pixel: int = 16                 # これより小さいドット絵は、線が混み合って形が残らないので作らない


def _centers(px: np.ndarray, py: np.ndarray):
    return px + 0.5, py + 0.5


def _grid(size: int, reps: int):
    n = size * reps
    ys, xs = np.mgrid[0:n, 0:n]
    return _centers(xs.astype(np.float64), ys.astype(np.float64))


def _check_step(size: int, step: int, name: str):
    if size <= 0 or size % step:
        raise MotifError(f"{name}のドット絵の大きさは {step} の倍数にしてください（今は {size}）")


# ---------------------------------------------------------------- 市松
def ichimatsu_vector(width: float, line: float, density: int):
    c = width / (2 * density)
    prims = []
    for j in range(2 * density):
        for i in range(2 * density):
            if (i + j) % 2:
                prims.append(("rect", i * c, j * c, c, c, FG))
    return width, width, prims


def ichimatsu_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 2 * density, "市松")
    c = size // (2 * density)
    ys, xs = np.mgrid[0:size * reps, 0:size * reps]
    return (((xs // c) + (ys // c)) % 2).astype(np.uint8)


# ---------------------------------------------------------------- メアンダー（雷文・Greek key）
# 8 × 8 マスで 1 回分の鍵の形。線も隙間も 1 マス。下の行（7）が横につながる線で、上の行（0）は帯と帯の間の隙間。
# 左の縦線から上へ → 上の横線 → 右の縦線を下へ → 左へ → 上へ → 右へ（内側に巻いて止まる）
MEANDER_KEY = (
    "........",
    "#######.",
    "#.....#.",
    "#.###.#.",
    "#.#...#.",
    "#.#####.",
    "#.......",
    "########",
)
MEANDER_CELLS = np.array([[ch == "#" for ch in row] for row in MEANDER_KEY], dtype=np.uint8)


def meander_vector(width: float, line: float, density: int):
    n = len(MEANDER_KEY)
    c = width / (n * density)
    prims = []
    for tj in range(density):
        for ti in range(density):
            for y, row in enumerate(MEANDER_KEY):
                x = 0
                while x < n:          # 横に続く「#」を 1 つの四角にまとめる
                    if row[x] == "#":
                        e = x
                        while e < n and row[e] == "#":
                            e += 1
                        prims.append(("rect", (ti * n + x) * c, (tj * n + y) * c, (e - x) * c, c, FG))
                        x = e
                    else:
                        x += 1
    return width, width, prims


def meander_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    n = len(MEANDER_KEY)
    _check_step(size, n * density, "メアンダー")
    c = size // (n * density)
    cells = np.tile(MEANDER_CELLS, (density * reps, density * reps))
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


# ---------------------------------------------------------------- 青海波
# 半径 R の同心円を、横に 2R、縦に R/2 ずつずらして（1 段おきに横に R ずらして）上の段から順に重ねる。
# 下の段の円が上の段の円を隠す。1 つの円は、外側から「柄の色の輪（太さ = 線）」と「地」を輪の数だけくり返す。
# タイルは横 2R・縦 2R（縦に 2 回くり返す）にして正方形にする。
def _seigaiha_rings(R: float, rings: int):
    return [R * (rings - k) / rings for k in range(rings)]


def seigaiha_vector(width: float, line: float, density: int, reps: int = 1):
    R = width / 2
    lw = line
    radii = _seigaiha_rings(R, density)
    if lw >= radii[-1]:
        raise MotifError("青海波の線が太すぎます（線の太さか輪の数を減らしてください）")
    prims = []
    rows = int(math.ceil(width * reps / (R / 2)))
    for j in range(-2, rows + 3):        # 上の段から順に（下の段ほど後に描いて上に重なる）
        y = j * R / 2
        off = R if j % 2 else 0.0
        for i in range(-1, reps + 2):
            cx = i * 2 * R + off
            for r in radii:
                prims.append(("circle", cx, y, r, FG))
                prims.append(("circle", cx, y, r - lw, BG))
    return width * reps, width * reps, prims


def seigaiha_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4, "青海波")
    R = size / 2
    radii = _seigaiha_rings(R, density)
    if dot_line >= radii[-1] or dot_line < 1:
        raise MotifError(f"青海波の {size} px では、線 {dot_line} ドット・輪 {density} 個は描けません（輪か線を減らしてください）")
    x, y = _grid(size, reps)
    # ドットを覆う円のうち、いちばん下の段（最後に描いた）円を探す
    best_j = np.full(x.shape, -10 ** 6, np.int64)
    best_d = np.zeros(x.shape)
    jr = np.floor(y / (R / 2)).astype(np.int64)
    for dj in range(-2, 4):
        j = jr + dj
        yc = j * (R / 2)
        off = np.where(j % 2 == 1, R, 0.0)
        for di in (-1, 0, 1):
            cx = (np.floor((x - off) / (2 * R)) + di) * 2 * R + off
            d = np.hypot(x - cx, y - yc)
            hit = (d < R) & (j > best_j)
            best_j = np.where(hit, j, best_j)
            best_d = np.where(hit, d, best_d)
    out = np.zeros(x.shape, np.uint8)
    for r in radii:
        out[(best_d >= r - dot_line) & (best_d < r)] = FG
    return out


# ---------------------------------------------------------------- 七宝
# 半径 R の円を、間隔 d = R√2 の正方形の格子に並べる（円周が 4 分の 1 ずつとなりの円と重なる）。
# 2 つの円が重なる所（花びらの形）を柄の色で塗る。1 つの円の中に、4 つの花びらに囲まれた星の形が残る。
def _lens(c1, c2, R, steps=24):
    (x1, y1), (x2, y2) = c1, c2
    a = math.atan2(y2 - y1, x2 - x1)
    pts = []
    for k in range(steps + 1):        # 円 1 の、円 2 の中にある弧（±45°）
        t = a - math.pi / 4 + (math.pi / 2) * k / steps
        pts.append((x1 + R * math.cos(t), y1 + R * math.sin(t)))
    b = a + math.pi
    for k in range(steps + 1):        # 円 2 の、円 1 の中にある弧
        t = b - math.pi / 4 + (math.pi / 2) * k / steps
        pts.append((x2 + R * math.cos(t), y2 + R * math.sin(t)))
    return pts


def shippo_vector(width: float, line: float, density: int):
    d = width / density
    R = d / math.sqrt(2)
    prims = []
    for j in range(-1, density + 1):
        for i in range(-1, density + 1):
            c = ((i + 0.5) * d, (j + 0.5) * d)
            prims.append(("poly", _lens(c, (c[0] + d, c[1]), R), FG))
            prims.append(("poly", _lens(c, (c[0], c[1] + d), R), FG))
    return width, width, prims


def shippo_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 2 * density, "七宝")
    d = size / density
    R = d / math.sqrt(2)
    x, y = _grid(size, reps)
    count = np.zeros(x.shape, np.int64)
    bi = np.floor(x / d)
    bj = np.floor(y / d)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            cx = (bi + di + 0.5) * d
            cy = (bj + dj + 0.5) * d
            count += (np.hypot(x - cx, y - cy) < R).astype(np.int64)
    return (count >= 2).astype(np.uint8)


# ---------------------------------------------------------------- 麻の葉
# 正三角形の格子（縦の線と、±30° の線）と、三角形の 3 つの頂点から中心へ引いた線。
# ベクターは本当の正三角形（タイルは横 2a・縦 2a/√3。縦横の比は無理数なので正方形にはならない）。
# ドット絵は、ドット絵で崩れない傾きに置き換える（30° → 1:2、60° → 2:1）。三角形は縦の辺 a・横の高さ a、
# 中心は縦の辺から a/4 の所（タイルは正方形。a = size / (2 × 密度)）。
# 16 px（a = 8）では線がほとんどのドットを埋めて形が残らないので、ドット絵は 32 px から（`min_pixel`）。
def _asanoha_segments(a: float, L: float, cx_ratio: float, ni: int, nj: int):
    """(x0, y0, x1, y1) の一覧。a: 三角形の横の高さ、L: 縦の辺、cx_ratio: 中心の、縦の辺からの距離（a に対する割合）。"""
    segs = []
    for i in range(-2, ni + 2):
        for j in range(-2, nj + 2):
            x = i * a
            y = j * L + (L / 2 if i % 2 else 0.0)
            A, B, C = (x, y), (x, y + L), (x + a, y + L / 2)
            segs += [(*A, *B), (*A, *C), (*B, *C)]                 # 右向きの三角形の辺（左向きの三角形の辺もこれで全部になる）
            g = (x + a * cx_ratio, y + L / 2)                       # 右向きの三角形の中心
            segs += [(*g, *A), (*g, *B), (*g, *C)]
            g2 = (x + a * (1 - cx_ratio), y + L)                    # 左向きの三角形（C・C+(0,L)・B）の中心
            segs += [(*g2, *C), (*g2, C[0], C[1] + L), (*g2, *B)]
    seen, out = set(), []
    for sg in segs:                                                  # 同じ線（向きが逆の物も）を 1 本にする
        a0, a1 = (round(sg[0], 6), round(sg[1], 6)), (round(sg[2], 6), round(sg[3], 6))
        k = (a0, a1) if a0 <= a1 else (a1, a0)
        if k not in seen:
            seen.add(k)
            out.append(sg)
    return out


def asanoha_vector(width: float, line: float, density: int):
    a = width / (2 * density)
    L = 2 * a / math.sqrt(3)
    height = L * density
    prims = [("line", *s, line, FG) for s in _asanoha_segments(a, L, 1 / 3, 2 * density, density)]
    return width, height, prims


def _draw_line(out: np.ndarray, x0: int, y0: int, x1: int, y1: int):
    """整数の端点の線を、長い方の軸に沿って 1 ドットずつ描く（もう一方は切り捨て。同じ直線の上の線はどこで切っても同じ並びになる）。
    はみ出した所はタイルの反対側へ回す（つなぎ目なし）。"""
    h, w = out.shape
    dx, dy = x1 - x0, y1 - y0
    if abs(dx) >= abs(dy):
        if dx < 0:
            x0, y0, x1, y1, dx, dy = x1, y1, x0, y0, -dx, -dy
        xs = np.arange(x0, x1 + 1)
        ys = y0 + ((xs - x0) * dy) // dx if dx else np.full(xs.shape, y0)
    else:
        if dy < 0:
            x0, y0, x1, y1, dx, dy = x1, y1, x0, y0, -dx, -dy
        ys = np.arange(y0, y1 + 1)
        xs = x0 + ((ys - y0) * dx) // dy
    out[ys % h, xs % w] = FG


def asanoha_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "麻の葉")
    a = size // (2 * density)
    out = np.zeros((size * reps, size * reps), np.uint8)
    for x0, y0, x1, y1 in _asanoha_segments(a, a, 0.25, 2 * density * reps, 2 * density * reps):
        _draw_line(out, int(x0), int(y0), int(x1), int(y1))
    return out


def _repeatable(fn):
    """密度が「くり返す回数」の文様は、幅と密度を reps 倍にすれば同じ格子のまま reps × reps 回分になる。"""
    def vector(width: float, line: float, density: int, reps: int = 1):
        w, h, prims = fn(width * reps, line, density * reps)
        return w, h, prims
    vector.__doc__ = fn.__doc__
    return vector


MOTIFS: dict[str, Motif] = {
    "seigaiha": Motif("seigaiha", seigaiha_vector, seigaiha_pixel, 4, 2.0, "1 つの円の輪の数", 4, density_is_count=True),
    "asanoha": Motif("asanoha", _repeatable(asanoha_vector), asanoha_pixel, 1, 1.0, "1 つのタイルに横・縦に何回くり返すか", 8,
                     min_pixel=32),
    "ichimatsu": Motif("ichimatsu", _repeatable(ichimatsu_vector), ichimatsu_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 2),
    "shippo": Motif("shippo", _repeatable(shippo_vector), shippo_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 2),
    "meander": Motif("meander", _repeatable(meander_vector), meander_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8),
}
