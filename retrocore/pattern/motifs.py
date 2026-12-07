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
- 地と柄のどちらかで塗り分ける文様（市松・メアンダー・青海波・七宝・鱗・立涌・矢絣・網代・檜垣・輪違い・子持ち格子・網目・千鳥格子・六芒星・八芒星・ケルトの組紐・三枡・算崩し・松皮菱・分銅つなぎ・行儀・鹿の子・角通し・八角形と四角形・ヘリンボーン・
  襷・滝縞・よろけ縞・山道・鮫・井桁・十字絣・ギンガムチェック・ダイヤモンド・ツイル・ケルトのキーパターン・花菱・入子菱・雪輪・霰・
  翁格子・ウィンドウペン・グレンチェック）は、
  ドットの中心で形の内か外かを決める
- 線の文様（麻の葉・亀甲・籠目・菱・毘沙門亀甲）は、整数の格子の上に、ドット絵で崩れない傾き（1:2・2:1・縦・横）の線を引く
- アーガイルは、塗り分けたひし形の上に、2:1 の傾きの線を色を入れ替えて引く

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


# ---------------------------------------------------------------- 鱗
# 三角形を横に並べ、1 段おきに半分ずらして積む。上向きの三角形を柄の色で塗り、あいだの下向きの三角形が地になる。
# ベクターは正三角形（タイルは横 2c × 縦 2 段分の高さ。縦横の比は無理数なので正方形にはならない。c = 幅 / (2 × 密度)）。
# ドット絵は、ドット絵で崩れない傾き（2:1）に置き換えて、高さを底辺と同じ c にする（タイルは正方形）。
# 三角形の内か外かはドットの中心で決める。
def uroko_vector(width: float, line: float, density: int):
    n = 2 * density
    c = width / n
    hh = c * math.sqrt(3) / 2
    prims = []
    for j in range(n):
        y = j * hh
        off = c / 2 if j % 2 else 0.0
        for i in range(-1, n + 1):
            x = i * c + off
            prims.append(("poly", [(x + c / 2, y), (x + c, y + hh), (x, y + hh)], FG))
    return width, hh * n, prims


def uroko_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "鱗")
    c = size // (2 * density)
    x, y = _grid(size, reps)
    row = np.floor(y / c)
    off = np.where(row % 2 == 1, c / 2, 0.0)
    u = np.mod(x - off, c)                      # 三角形の中の横の位置（0〜c）
    v = y - row * c                             # 段の中の縦の位置（上が 0）
    return (np.abs(u - c / 2) < v / 2).astype(np.uint8)


# ---------------------------------------------------------------- 亀甲
# 六角形を蜂の巣のように並べた線（左右の辺が縦の向き）と、それぞれの六角形の中の、小さな六角形（二重の亀甲）。
# 六角形は、中心から左右の辺まで w・斜めの辺の縦 dy・縦の辺 L。段は L + dy ずつ下げ、1 段おきに横に w ずらす。
# タイルは横に 2 つ・縦に 2 段（横 4w・縦 2(L + dy)）を密度の回数。
# ベクターは正六角形（辺 s: w = s√3/2・dy = s/2・L = s。タイルは横 2√3 s・縦 3s で、正方形にはならない）。内の六角形は半分の大きさ。
# ドット絵は斜めの辺を 1:2 の傾きに置き換える（w = 2m・dy = m・L = 3m。タイルは 8m の正方形。m = size / (8 × 密度)）。
# 内の六角形も同じ傾きで頂点が整数になるように、大きさ (2t, t, 1.5t) の t を m / 2 にいちばん近い偶数にする。
# 16 px（m = 2）では内の六角形が描けず、線が混み合うので、ドット絵は 32 px から（`min_pixel`）。
KIKKO_INNER = 0.5


def _hexagon(cx: float, cy: float, w: float, dy: float, half_l: float):
    """左右の辺が縦の六角形の頂点（上から時計回り）。"""
    return [(cx, cy - half_l - dy), (cx + w, cy - half_l), (cx + w, cy + half_l),
            (cx, cy + half_l + dy), (cx - w, cy + half_l), (cx - w, cy - half_l)]


def _edges(poly):
    return [(*poly[k], *poly[(k + 1) % len(poly)]) for k in range(len(poly))]


def _kikko_segments(w: float, dy: float, half_l: float, inner: tuple, ni: int, nj: int):
    """外と内の六角形の辺の一覧（となりの六角形と同じ辺は 1 本）。ni: 横の数、nj: 段の数。"""
    segs, seen = [], set()
    step_y = 2 * half_l + dy
    for j in range(-1, nj + 2):
        for i in range(-1, ni + 2):
            cx = i * 2 * w + (w if j % 2 else 0.0)
            cy = j * step_y
            for e in _edges(_hexagon(cx, cy, w, dy, half_l)) + _edges(_hexagon(cx, cy, *inner)):
                a0, a1 = (round(e[0], 6), round(e[1], 6)), (round(e[2], 6), round(e[3], 6))
                key = (a0, a1) if a0 <= a1 else (a1, a0)
                if key not in seen:
                    seen.add(key)
                    segs.append(e)
    return segs


def kikko_vector(width: float, line: float, density: int):
    s = width / (2 * math.sqrt(3) * density)
    w, dy, hl = s * math.sqrt(3) / 2, s / 2, s / 2
    k = KIKKO_INNER
    segs = _kikko_segments(w, dy, hl, (w * k, dy * k, hl * k), 2 * density, 2 * density)
    return width, 3 * s * density, [("line", *e, line, FG) for e in segs]


def kikko_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "亀甲")
    m = size // (8 * density)
    t = 2 * int(math.floor(m / 4 + 0.5))         # m / 2 にいちばん近い偶数（同じ近さなら大きい方）
    out = np.zeros((size * reps, size * reps), np.uint8)
    n = 2 * density * reps
    for x0, y0, x1, y1 in _kikko_segments(2 * m, m, 1.5 * m, (2 * t, t, 1.5 * t), n, n):
        # 中心を (2m, 1.5m + m) にずらして、頂点を整数にする（m・t は偶数）
        ox, oy = 2 * m, 2.5 * m
        _draw_line(out, int(x0 + ox), int(y0 + oy), int(x1 + ox), int(y1 + oy))
    return out


# ---------------------------------------------------------------- 八芒星（イスラム幾何学）
# 正方形と、それを 45° 回した正方形を重ねた 8 つの角の星を、市松の位置（間隔 p の格子の、i + j が偶数の所）に並べる。
# 斜めのとなりの星と角の先で触れ、星のあいだに十字の形の地が残る（星と十字の文様）。星の大きさは正方形の半分の辺 r = p / 2。
# タイルは 2p の正方形（p = 幅 / (2 × 密度)）。ドット絵はドットの中心で星の内か外かを決める。
def _star8(cx: float, cy: float, r: float):
    pts = []
    rin = r / math.cos(math.pi / 8)            # 2 つの正方形の辺が交わる所（へこんだ角）
    for k in range(16):
        t = k * math.pi / 8
        rad = r * math.sqrt(2) if k % 2 == 0 else rin
        pts.append((cx + rad * math.cos(t), cy + rad * math.sin(t)))
    return pts


def star_vector(width: float, line: float, density: int):
    p = width / (2 * density)
    prims = []
    for j in range(-1, 2 * density + 2):
        for i in range(-1, 2 * density + 2):
            if (i + j) % 2 == 0:
                prims.append(("poly", _star8(i * p, j * p, p / 2), FG))
    return width, width, prims


def star_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "八芒星")
    p = size / (2 * density)
    r = p / 2
    x, y = _grid(size, reps)
    # いちばん近い星の中心（市松の位置）からの位置
    i0, j0 = np.floor(x / p), np.floor(y / p)
    out = np.zeros(x.shape, bool)
    for dj in (0, 1):
        for di in (0, 1):
            ci, cj = i0 + di, j0 + dj
            on = (ci + cj) % 2 == 0
            dx, dy = np.abs(x - ci * p), np.abs(y - cj * p)
            inside = ((dx < r) & (dy < r)) | (dx + dy < r * math.sqrt(2))
            out |= on & inside
    return out.astype(np.uint8)


# ---------------------------------------------------------------- ケルトの組紐（プレイト）
# 右上がりと右下がりの帯（45°）を格子に組み、交わる所で上と下を交互にする（どの帯をたどっても、上・下・上・下と続く）。
# 上を通る帯のまわりに地の色の隙間を空けて、下を通る帯が切れて見えるようにする。
# u = x − y・v = x + y で、帯は u・v が 2q の倍数の所。帯の太さ（u で測った半分）は 15q/32、隙間は q/4
# （縁がドットの中心をちょうど通らないように半端にする。隙間は、対角線の上のドット（v が 1 つおき）でも切れて見える太さ）。
# 交わる所の x / q が偶数なら右下がり（u の帯）が上。タイルは 2q の正方形（q = 幅 / (2 × 密度)）。
# ドット絵はドットの中心で決める（帯の縁が斜めのドットの並びにそろうように、q を 8 の倍数にする）。
CELTIC_BAND = 15 / 32
CELTIC_GAP = 1 / 4


def _uv_rect(u0: float, u1: float, v0: float, v1: float):
    """u = x − y、v = x + y で u0〜u1・v0〜v1 の範囲（45° 回した四角）の頂点。"""
    return [((u + v) / 2, (v - u) / 2) for u, v in ((u0, v0), (u1, v0), (u1, v1), (u0, v1))]


def celtic_vector(width: float, line: float, density: int):
    q = width / (2 * density)
    W, G = CELTIC_BAND * q, CELTIC_GAP * q
    n = 2 * density
    lo, hi = -2 * q * (n + 2), 2 * q * (2 * n + 2)
    prims = []
    for k in range(-n - 1, n + 2):                       # 帯をまず全部描く（下を通る所も含めて）
        c = 2 * q * k
        prims.append(("poly", _uv_rect(c - W, c + W, lo, hi), FG))
    for k in range(-1, 2 * n + 2):
        c = 2 * q * k
        prims.append(("poly", _uv_rect(lo, hi, c - W, c + W), FG))
    L = W + G
    for a in range(-n - 1, n + 2):                       # 交わる所ごとに、上を通る帯のまわりを地で空けてから描き直す
        for b in range(-1, 2 * n + 2):
            uc, vc = 2 * q * a, 2 * q * b
            if (a + b) % 2 == 0:                         # x / q = a + b
                prims.append(("poly", _uv_rect(uc - L, uc + L, vc - L, vc + L), BG))
                prims.append(("poly", _uv_rect(uc - W, uc + W, vc - L, vc + L), FG))
            else:
                prims.append(("poly", _uv_rect(uc - L, uc + L, vc - L, vc + L), BG))
                prims.append(("poly", _uv_rect(uc - L, uc + L, vc - W, vc + W), FG))
    return width, width, prims


def celtic_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "ケルトの組紐")
    q = size // (2 * density)
    W, G = CELTIC_BAND * q, CELTIC_GAP * q
    x, y = _grid(size, reps)
    u, v = x - y, x + y                                  # ドットの中心では整数
    a = np.floor(u / (2 * q) + 0.5)
    b = np.floor(v / (2 * q) + 0.5)
    du, dv = np.abs(u - 2 * q * a), np.abs(v - 2 * q * b)
    u_over = (a + b) % 2 == 0
    d_over = np.where(u_over, du, dv)
    d_under = np.where(u_over, dv, du)
    on = (d_over < W) | ((d_under < W) & (d_over >= W + G))
    return on.astype(np.uint8)


# ---------------------------------------------------------------- 籠目
# 竹の籠の目。横の線と、±60° の線の 3 つの向きの線で、六角形のまわりを三角形が囲む形（3 つの線が 1 点で交わらない）。
# 斜めの線どうしは横の線の高さ h の倍数の所で交わり、横の線はそのちょうど間（h/2 + kh）を通る。斜めの線は横に P ずつ。
# ベクターは正三角形（h = P√3/2。タイルは横 2P・縦 2h を密度の回数。正方形にはならない）。
# ドット絵は 60° を 2:1 の傾きに置き換える（h = P。タイルは 2P の正方形。P = size / (2 × 密度) は偶数）。
def kagome_vector(width: float, line: float, density: int):
    P = width / (2 * density)
    h = P * math.sqrt(3) / 2
    height = 2 * h * density
    n = 2 * density
    prims = []
    # 線は交わる所ごとの短い線に分けて描く（長い線だと、描く道具の丸めでタイルごとに線の位置が少しずれる）
    for k in range(-1, n + 1):
        y = h / 2 + k * h
        for i in range(-1, n + 1):
            prims.append(("line", i * P, y, (i + 1) * P, y, line, FG))
    for k in range(-1, n + 1):
        y = k * h
        for i in range(-n - 2, 2 * n + 3):
            x = i * P + k * P / 2                       # 斜めの線（右下がり・左下がり）が y = kh で交わる所
            for sx in (1, -1):
                prims.append(("line", x, y, x + sx * P / 2, y + h, line, FG))
    return width, height, prims


def kagome_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "籠目")
    P = size // (2 * density)
    N = size * reps
    out = np.zeros((N, N), np.uint8)
    out[P // 2::P, :] = FG
    for i in range(N // P):
        _draw_line(out, i * P, 0, i * P + N // 2, N)
        _draw_line(out, i * P, 0, i * P - N // 2, N)
    return out


# ---------------------------------------------------------------- 立涌
# ふくらんではすぼまる縦の帯（水蒸気が立ちのぼる様子）。帯は横に S ずつ並べ、となりの帯はふくらむ所とすぼまる所を入れ替える。
# 帯の半分の幅は a + b cos(2π y / λ)（λ = 2S。a = 3S/10・b = S/5。すぼまった所でも 16 px で 2 ドット残り、帯が途切れない）。タイルは 2S の正方形（S = 幅 / (2 × 密度)）。
# ドット絵はドットの中心で帯の内か外かを決める。
TATEWAKU_A = 3 / 10
TATEWAKU_B = 1 / 5


def _tatewaku_half(y, S: float, k):
    return S * (TATEWAKU_A + TATEWAKU_B * np.cos(math.pi * y / S + math.pi * k))


def tatewaku_vector(width: float, line: float, density: int):
    S = width / (2 * density)
    n = 2 * density
    ys = -S + np.arange(24 * (n + 2) + 1) * (S / 12)          # S を 12 に分けた点（くり返しても同じ所を通る）
    prims = []
    for k in range(-1, n + 1):
        cx = (k + 0.5) * S
        half = _tatewaku_half(ys, S, k)
        pts = [(float(cx + d), float(y)) for y, d in zip(ys, half)]
        pts += [(float(cx - d), float(y)) for y, d in zip(ys[::-1], half[::-1])]
        prims.append(("poly", pts, FG))
    return width, width, prims


def tatewaku_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "立涌")
    S = size / (2 * density)
    x, y = _grid(size, reps)
    k = np.floor(x / S)
    return (np.abs(x - (k + 0.5) * S) < _tatewaku_half(y, S, k)).astype(np.uint8)


# ---------------------------------------------------------------- 矢絣
# 矢の羽根を縦に並べた文様。幅 S の列の中に、山の形（45°）の帯を S ごとに積み、帯の太さは S/2。となりの列は S/2 ずらす。
# タイルは 2S の正方形（S = 幅 / (2 × 密度)）。ドット絵はドットの中心で決める。
def yagasuri_vector(width: float, line: float, density: int):
    S = width / (2 * density)
    n = 2 * density
    prims = []
    for k in range(n):
        cx = (k + 0.5) * S
        off = S / 2 if k % 2 else 0.0
        for j in range(-2, n + 2):
            y = j * S + off
            prims.append(("poly", [(cx - S / 2, y + S / 2), (cx, y), (cx + S / 2, y + S / 2), (cx + S / 2, y + S),
                                   (cx, y + S / 2), (cx - S / 2, y + S)], FG))
    return width, width, prims


def yagasuri_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "矢絣")
    S = size // (2 * density)
    x, y = _grid(size, reps)
    k = np.floor(x / S)
    off = np.where(k % 2 == 1, S / 2, 0.0)
    return (np.mod(y - off - np.abs(x - (k + 0.5) * S), S) < S / 2).astype(np.uint8)


# ---------------------------------------------------------------- 網代・檜垣
# 網代: 正方形のマスを市松に分け、マスの中に板を 2 枚ずつ、横と縦を交互に並べる（板と板のあいだに地の隙間）。
# マスの大きさ C = 幅 / (2 × 密度)。タイルは 2C の正方形。
# 檜垣: 網代を 45° 回した形（檜の薄い板を斜めに編んだ垣根）。u = x − y・v = x + y で、大きさ D のマスを市松に分け、
# マスの中に、u か v に沿った板を 2 枚ずつ交互に並べる（板と隙間は同じ太さ）。D = 幅 / 密度。タイルは D の正方形。
# ドットの中心では u・v が整数なので、マスと板の境を 0.5 ずらして、境がドットの中心を通らないようにする。
AJIRO_GAP = 1 / 4        # 板の幅（C/2）に対する隙間の割合


def ajiro_vector(width: float, line: float, density: int):
    C = width / (2 * density)
    s, g = C / 2, C / 2 * AJIRO_GAP
    prims = []
    for j in range(2 * density):
        for i in range(2 * density):
            x, y = i * C, j * C
            for t in range(2):
                if (i + j) % 2 == 0:           # 横の板
                    prims.append(("rect", x, y + t * s, C, s - g, FG))
                else:
                    prims.append(("rect", x + t * s, y, s - g, C, FG))
    return width, width, prims


def ajiro_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "網代")
    C = size // (2 * density)
    s, g = C / 2, C / 2 * AJIRO_GAP
    x, y = _grid(size, reps)
    horiz = (np.floor(x / C) + np.floor(y / C)) % 2 == 0
    t = np.where(horiz, y, x)
    return (np.mod(t, s) < s - g).astype(np.uint8)


def higaki_vector(width: float, line: float, density: int):
    D = width / density
    s = D / 2
    prims = []
    for a in range(-density - 2, density + 2):
        for b in range(-2, 2 * density + 2):
            u0, v0 = 0.5 + a * D, 0.5 + b * D
            for k in range(2):
                if (a + b) % 2 == 0:           # u の向きに板を並べる
                    prims.append(("poly", _uv_rect(u0 + k * s, u0 + k * s + s / 2, v0, v0 + D), FG))
                else:
                    prims.append(("poly", _uv_rect(u0, u0 + D, v0 + k * s, v0 + k * s + s / 2), FG))
    return width, width, prims


def higaki_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "檜垣")
    D = size // density
    s = D / 2
    x, y = _grid(size, reps)
    u, v = x - y - 0.5, x + y - 0.5
    first = (np.floor(u / D) + np.floor(v / D)) % 2 == 0
    t = np.where(first, u, v)
    return (np.mod(t, s) < s / 2).astype(np.uint8)

# ---------------------------------------------------------------- 菱
# ひし形の格子（2:1 の傾きの線。ひし形は横 P・縦 2P）と、それぞれのひし形の中の、半分の大きさの塗ったひし形。
# s1 = x − y/2・s2 = x + y/2 で、線は s1・s2 が P の倍数の所。ベクターもドット絵と同じ形（タイルは 2P の正方形。P = 幅 / (2 × 密度)）。
# 16 px（P = 8）では内のひし形が線にくっついて形が残らないので、ドット絵は 32 px から（`min_pixel`）。
def _hishi_lattice(P: float, n: int):
    """(線の一覧, 内のひし形の一覧)。"""
    segs, diamonds = [], []
    for k in range(-1, 2 * n + 1):
        y = k * P
        for i in range(-n - 2, 2 * n + 3):
            x = i * P + k * P / 2
            segs += [(x, y, x + P / 2, y + P), (x, y, x - P / 2, y + P)]
            # (x, y) の真下のひし形（中心 (x, y + P)）
            cx, cy = x, y + P
            diamonds.append([(cx, cy - P / 2), (cx + P / 4, cy), (cx, cy + P / 2), (cx - P / 4, cy)])
    return segs, diamonds


def hishi_vector(width: float, line: float, density: int):
    P = width / (2 * density)
    segs, diamonds = _hishi_lattice(P, 2 * density)
    prims = [("poly", d, FG) for d in diamonds] + [("line", *sg, line, FG) for sg in segs]
    return width, width, prims


def hishi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "菱")
    P = size // (2 * density)
    N = size * reps
    x, y = _grid(size, reps)
    f1 = np.mod(x - y / 2, P) - P / 2
    f2 = np.mod(x + y / 2, P) - P / 2
    out = ((np.abs(f1) + np.abs(f2) < P / 2) & (np.abs(f1) < P / 4) & (np.abs(f2) < P / 4)).astype(np.uint8)
    for i in range(N // P):
        _draw_line(out, i * P, 0, i * P + N // 2, N)
        _draw_line(out, i * P, 0, i * P - N // 2, N)
    return out


# ---------------------------------------------------------------- 輪違い
# 同じ大きさの輪を、間隔 d の正方形の格子に並べ、となりの輪と 4 分の 1 ずつ重ねる（七宝と同じ並び。七宝は重なりを塗り、こちらは輪の線）。
# 輪の半径 R = d/√2、線の太さ d/6。ベクターは短い線をつないで輪を描く。ドット絵はドットの中心で決める。
WACHIGAI_LINE = 1 / 6


def wachigai_vector(width: float, line: float, density: int):
    d = width / density
    R = d / math.sqrt(2)
    t = d * WACHIGAI_LINE
    prims = []
    steps = 64
    for j in range(-1, density + 1):
        for i in range(-1, density + 1):
            cx, cy = (i + 0.5) * d, (j + 0.5) * d
            pts = [(cx + R * math.cos(2 * math.pi * k / steps), cy + R * math.sin(2 * math.pi * k / steps))
                   for k in range(steps + 1)]
            prims += [("line", *pts[k], *pts[k + 1], t, FG) for k in range(steps)]
    return width, width, prims


def wachigai_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 2 * density, "輪違い")
    d = size / density
    R = d / math.sqrt(2)
    t = d * WACHIGAI_LINE
    x, y = _grid(size, reps)
    bi, bj = np.floor(x / d), np.floor(y / d)
    out = np.zeros(x.shape, bool)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            r = np.hypot(x - (bi + di + 0.5) * d, y - (bj + dj + 0.5) * d)
            out |= np.abs(r - R) < t / 2
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 子持ち格子
# 太い線の横に細い線を添えた格子（親と子）。マスの大きさ C の中で、太い線 2u・隙間 u・細い線 u（u = C/16）を縦と横に。
# タイルはマス 1 つを密度の回数（C = 幅 / 密度）。
KOMOCHI_BANDS = ((0, 2), (3, 4))      # u を単位にした (始め, 終わり)


def komochi_vector(width: float, line: float, density: int):
    C = width / density
    u = C / 16
    prims = []
    for k in range(density):
        for a, b in KOMOCHI_BANDS:
            prims.append(("rect", k * C + a * u, 0, (b - a) * u, width, FG))
            prims.append(("rect", 0, k * C + a * u, width, (b - a) * u, FG))
    return width, width, prims


def komochi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "子持ち格子")
    C = size // density
    u = C / 16
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    for t in (np.mod(x, C) / u, np.mod(y, C) / u):
        for a, b in KOMOCHI_BANDS:
            out |= (t >= a) & (t < b)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 網目
# 漁の網の目。y = kH + (H/2) cos(πx/H) と y = kH − (H/2) cos(πx/H) の 2 組の曲線が、山と谷で触れ合って目の形を作る。
# 線の太さ H/6（曲線に直角な向きで測る）。タイルは 2H の正方形（H = 幅 / (2 × 密度)）。
AMIME_LINE = 1 / 6


def amime_vector(width: float, line: float, density: int):
    H = width / (2 * density)
    t = H * AMIME_LINE
    n = 2 * density
    xs = np.arange(-24, 24 * (n + 1) + 1) * (H / 24)           # H を 24 に分けた点（くり返しても同じ所を通る）
    prims = []
    for k in range(-1, n + 2):
        for sgn in (1, -1):
            ys = k * H + sgn * (H / 2) * np.cos(math.pi * xs / H)
            dy = -sgn * (math.pi / 2) * np.sin(math.pi * xs / H)  # 傾き
            norm = np.sqrt(1 + dy ** 2)
            nx, ny = -dy / norm * (t / 2), 1 / norm * (t / 2)    # 曲線に直角な向き（太さの半分）
            pts = [(float(a + b), float(c + d)) for a, b, c, d in zip(xs, nx, ys, ny)]
            pts += [(float(a - b), float(c - d)) for a, b, c, d in zip(xs[::-1], nx[::-1], ys[::-1], ny[::-1])]
            prims.append(("poly", pts, FG))                     # 太さのある曲線を 1 つの多角形にする
    return width, width, prims


def amime_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "網目")
    H = size / (2 * density)
    t = H * AMIME_LINE
    x, y = _grid(size, reps)
    c = (H / 2) * np.cos(math.pi * x / H)
    slope = np.sqrt(1 + ((math.pi / 2) * np.sin(math.pi * x / H)) ** 2)
    out = np.zeros(x.shape, bool)
    for f in (c, -c):
        dy = np.mod(y - f + H / 2, H) - H / 2           # いちばん近い k の曲線までの縦の差
        out |= np.abs(dy) / slope < t / 2
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 千鳥格子
# 経糸・緯糸を 4 本ずつ 2 色にして、2 本ずつずらす綾織り（2/2 の綾）で織った形（千鳥が並んで飛ぶような形）。
# 8 × 8 本で 1 回分。糸の太さ c = 幅 / (8 × 密度)。どちらの糸が上に出るかは (x − y) を 4 で割った余りで決める。
def _chidori_cells(n: int) -> np.ndarray:
    i = np.arange(n)
    warp = ((i % 8) < 4).astype(np.uint8)[None, :]          # 縦の糸の色（列ごと）
    weft = ((i % 8) < 4).astype(np.uint8)[:, None]          # 横の糸の色（行ごと）
    top = np.mod(i[None, :] - i[:, None], 4) < 2
    return np.where(top, warp, weft).astype(np.uint8)


def chidori_vector(width: float, line: float, density: int):
    n = 8 * density
    c = width / n
    cells = _chidori_cells(n)
    prims = []
    for y in range(n):
        x = 0
        while x < n:
            if cells[y, x]:
                e = x
                while e < n and cells[y, e]:
                    e += 1
                prims.append(("rect", x * c, y * c, (e - x) * c, c, FG))
                x = e
            else:
                x += 1
    return width, width, prims


def chidori_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "千鳥格子")
    c = size // (8 * density)
    cells = _chidori_cells(8 * density * reps)
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


# ---------------------------------------------------------------- 渦のメアンダー
# メアンダーの鍵を、マスを増やして内側へ何回も巻き込んだ形（16 × 16 マス）。線も隙間も 1 マス。
# 下の行が横につながる線で、左の縦線から上へ → 右へ → 下へ → 左へ … と、長さを 2 マスずつ縮めながら内側へ巻く。
# 8 × 8 マスで同じ作り方をすると、今のメアンダー（`MEANDER_KEY`）と同じ形になる。
def spiral_key(n: int) -> np.ndarray:
    cells = np.zeros((n, n), np.uint8)
    cells[n - 1, :] = 1
    x, y = 0, n - 1
    moves = ((0, -1), (1, 0), (0, 1), (-1, 0))         # 上・右・下・左
    length, k = n - 2, 0
    while length > 0:
        dx, dy = moves[k % 4]
        for _ in range(length):
            x, y = x + dx, y + dy
            cells[y, x] = 1
        if k % 2 == 1:
            length -= 2
        k += 1
    return cells


SPIRAL_N = 16
SPIRAL_CELLS = spiral_key(SPIRAL_N)


def spiral_vector(width: float, line: float, density: int):
    n = SPIRAL_N
    c = width / (n * density)
    prims = []
    for tj in range(density):
        for ti in range(density):
            for y in range(n):
                x = 0
                while x < n:
                    if SPIRAL_CELLS[y, x]:
                        e = x
                        while e < n and SPIRAL_CELLS[y, e]:
                            e += 1
                        prims.append(("rect", (ti * n + x) * c, (tj * n + y) * c, (e - x) * c, c, FG))
                        x = e
                    else:
                        x += 1
    return width, width, prims


def spiral_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, SPIRAL_N * density, "渦のメアンダー")
    c = size // (SPIRAL_N * density)
    cells = np.tile(SPIRAL_CELLS, (density * reps, density * reps))
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


# ---------------------------------------------------------------- 六芒星（イスラム幾何学）
# 上向きと下向きの三角形を重ねた 6 つの角の星を、段ごとに半分ずらして並べる（星のあいだに六角形の地が残る）。
# 三角形の底辺 3m・高さ h。上向きの三角形は中心から上へ 2h/3・下へ h/3。星は横に 4m・段は縦に 4h/3 ごと。
# ベクターは正三角形（h = 3m·√3/2。タイルは横 8m・縦 8h/3 で、正方形にはならない。m = 幅 / (8 × 密度)）。
# ドット絵は斜めの辺を 2:1 の傾きに置き換えて h = 3m にする（タイルは 8m の正方形。m は偶数）。ドットの中心で決める。
def _hexagram(cx: float, cy: float, m: float, h: float):
    b = 1.5 * m
    up = [(cx, cy - 2 * h / 3), (cx + b, cy + h / 3), (cx - b, cy + h / 3)]
    down = [(cx, cy + 2 * h / 3), (cx - b, cy - h / 3), (cx + b, cy - h / 3)]
    return up, down


def hexagram_vector(width: float, line: float, density: int):
    m = width / (8 * density)
    h = 3 * m * math.sqrt(3) / 2
    V = 4 * h / 3
    rows = 2 * density
    prims = []
    for j in range(-1, rows + 2):
        for i in range(-1, 2 * density + 2):
            cx = i * 4 * m + (2 * m if j % 2 else 0.0)
            up, down = _hexagram(cx, j * V, m, h)
            prims += [("poly", up, FG), ("poly", down, FG)]
    return width, V * rows, prims


def hexagram_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "六芒星")
    m = size // (8 * density)
    h = 3 * m
    V = 4 * m
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    j0 = np.floor(y / V)
    for dj in (-1, 0, 1):
        j = j0 + dj
        cy = j * V
        off = np.where(j % 2 == 1, 2 * m, 0.0)
        i0 = np.floor((x - off) / (4 * m))
        for di in (-1, 0, 1):
            cx = (i0 + di) * 4 * m + off
            dx = np.abs(x - cx)
            up = (y > cy - 2 * h / 3) & (y < cy + h / 3) & (dx < (y - (cy - 2 * h / 3)) / 2)
            down = (y > cy - h / 3) & (y < cy + 2 * h / 3) & (dx < ((cy + 2 * h / 3) - y) / 2)
            out |= up | down
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 三枡
# 大きさの違う正方形を 3 つ入れ子にした形（枡を 3 つ重ねて上から見た形）を、正方形のマスに 1 つずつ並べる。
# マスの大きさ C = 幅 / 密度・u = C/16。マスの縁からの距離（u で測る）が 1〜3・4〜6 の所が線（太さ 2u・あいだ u）で、
# いちばん内（7 から内）は塗った 2u の四角。となりのマスとは 2u 空く。
MIMASU_BANDS = ((1, 3), (4, 6), (7, 9))       # 縁からの距離（u を単位にした (始め, 終わり)）。真ん中は 8u なので、いちばん内は塗った 2u の四角


def mimasu_vector(width: float, line: float, density: int):
    C = width / density
    u = C / 16
    prims = []
    for j in range(density):
        for i in range(density):
            x, y = i * C, j * C
            for a, b in MIMASU_BANDS:
                prims.append(("rect", x + a * u, y + a * u, C - 2 * a * u, C - 2 * a * u, FG))
                if b < 8:
                    prims.append(("rect", x + b * u, y + b * u, C - 2 * b * u, C - 2 * b * u, BG))
    return width, width, prims


def mimasu_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "三枡")
    C = size // density
    u = C / 16
    x, y = _grid(size, reps)
    lx, ly = np.mod(x, C), np.mod(y, C)
    edge = np.minimum(np.minimum(lx, C - lx), np.minimum(ly, C - ly)) / u      # 縁からの距離（ドットの中心）
    out = np.zeros(x.shape, bool)
    for a, b in MIMASU_BANDS:
        out |= (edge > a) & (edge < b)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 算崩し
# 占いに使う算木（細い棒）を 3 本ずつ組にして、正方形のマスに横と縦を互い違いに並べた形（市松に置く）。
# マスの大きさ C = 幅 / (2 × 密度)・u = C/8。棒は太さ 2u・あいだ u（横に置くマスでは縦の 0〜2u・3u〜5u・6u〜8u）。
# 棒の長さはマスの両端を u ずつ空ける（となりの、向きの違うマスの棒とくっつかないように）。
SANKUZUSHI_BARS = ((0, 2), (3, 5), (6, 8))


def sankuzushi_vector(width: float, line: float, density: int):
    C = width / (2 * density)
    u = C / 8
    prims = []
    for j in range(2 * density):
        for i in range(2 * density):
            x, y = i * C, j * C
            for a, b in SANKUZUSHI_BARS:
                if (i + j) % 2 == 0:        # 横の棒
                    prims.append(("rect", x + u, y + a * u, C - 2 * u, (b - a) * u, FG))
                else:
                    prims.append(("rect", x + a * u, y + u, (b - a) * u, C - 2 * u, FG))
    return width, width, prims


def sankuzushi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "算崩し")
    C = size // (2 * density)
    u = C / 8
    x, y = _grid(size, reps)
    horiz = (np.floor(x / C) + np.floor(y / C)) % 2 == 0
    along = np.where(horiz, np.mod(x, C), np.mod(y, C)) / u        # 棒の向きの位置
    across = np.where(horiz, np.mod(y, C), np.mod(x, C)) / u       # 棒に直角な向きの位置
    out = (along > 1) & (along < 7)
    bar = np.zeros(x.shape, bool)
    for a, b in SANKUZUSHI_BARS:
        bar |= (across > a) & (across < b)
    return (out & bar).astype(np.uint8)


# ---------------------------------------------------------------- 松皮菱
# 横に長いひし形の上と下に、半分の大きさのひし形を重ねた形（松の木の皮がはがれた形に見立てる）。
# 間隔 S の正方形の格子と、その真ん中（S/2, S/2 ずらした所）に置く。大きなひし形は半分の幅 a = 7S/16・半分の高さ b = S/5、
# 小さなひし形は (a/2, b/2) で、大きなひし形の上と下の角に中心を置く（全体の高さは 3b = 3S/5。となりの形とは離れる）。S = 幅 / 密度。
# ドット絵はドットの中心で内か外かを決める（S は 16 の倍数）。
MATSUKAWA_A = 7 / 16
MATSUKAWA_B = 1 / 5


def _matsukawa_parts(cx: float, cy: float, S: float):
    a, b = MATSUKAWA_A * S, MATSUKAWA_B * S
    return [(cx, cy, a, b), (cx, cy - b, a / 2, b / 2), (cx, cy + b, a / 2, b / 2)]


def matsukawabishi_vector(width: float, line: float, density: int):
    S = width / density
    prims = []
    for j in range(-1, density + 1):
        for i in range(-1, density + 1):
            for cx, cy in ((i * S, j * S), ((i + 0.5) * S, (j + 0.5) * S)):
                for px, py, a, b in _matsukawa_parts(cx, cy, S):
                    prims.append(("poly", [(px, py - b), (px + a, py), (px, py + b), (px - a, py)], FG))
    return width, width, prims


def matsukawabishi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "松皮菱")
    S = size / density
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    for ox in (0.0, 0.5):
        lx = np.mod(x - ox * S + S / 2, S) - S / 2          # いちばん近い中心からの位置
        ly = np.mod(y - ox * S + S / 2, S) - S / 2
        for px, py, a, b in _matsukawa_parts(0.0, 0.0, S):
            out |= np.abs(lx - px) / a + np.abs(ly - py) / b < 1
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 分銅つなぎ
# 七宝と同じ並びの円（半径 R = d/√2・間隔 d）の弧のうち、市松の片方の円は上と下の弧、もう片方は左と右の弧だけを使ってつなぐ。
# 弧で囲まれた所が、円の左右（または上下）を弧で削った分銅（天秤のおもり）の形になる。横向きの分銅を柄、縦向きを地で塗り分ける。
# 柄の円の中で、左右のとなりの円（地の円）と重なる所だけが地になる。マスの大きさ d = 幅 / (2 × 密度)。タイルは 2d の正方形。
def _arc(cx: float, cy: float, R: float, t0: float, t1: float, steps: int = 24):
    return [(cx + R * math.cos(t0 + (t1 - t0) * k / steps), cy + R * math.sin(t0 + (t1 - t0) * k / steps))
            for k in range(steps + 1)]


def fundo_vector(width: float, line: float, density: int):
    d = width / (2 * density)
    R = d / math.sqrt(2)
    q = math.pi / 4
    prims = []
    for j in range(-1, 2 * density + 1):
        for i in range(-1, 2 * density + 1):
            if (i + j) % 2:
                continue
            cx, cy = (i + 0.5) * d, (j + 0.5) * d
            pts = _arc(cx, cy, R, q, 3 * q)                          # 下の弧（y は下向き）
            pts += _arc(cx - d, cy, R, q, -q)[1:]                     # 左のとなりの円の右の弧（へこんだ辺）
            pts += _arc(cx, cy, R, 5 * q, 7 * q)[1:]                  # 上の弧
            pts += _arc(cx + d, cy, R, 5 * q, 3 * q)[1:-1]            # 右のとなりの円の左の弧
            prims.append(("poly", pts, FG))
    return width, width, prims


def fundo_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "分銅つなぎ")
    d = size / (2 * density)
    R = d / math.sqrt(2)
    x, y = _grid(size, reps)
    bi, bj = np.floor(x / d), np.floor(y / d)
    out = np.zeros(x.shape, bool)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            i, j = bi + di, bj + dj
            cx, cy = (i + 0.5) * d, (j + 0.5) * d
            inside = ((i + j) % 2 == 0) & (np.hypot(x - cx, y - cy) < R)
            side = (np.hypot(x - cx + d, y - cy) < R) | (np.hypot(x - cx - d, y - cy) < R)
            out |= inside & ~side
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 行儀・鹿の子・角通し（江戸小紋）
# 行儀: 小さな点を斜め 45° の格子（間隔 p の格子の、i + j が偶数の所）に並べる。点の半径 0.4p。
# 鹿の子: 絞り染めの粒。行儀と同じ並びに、真ん中に地の穴が空いた小さな四角（半分の辺 0.4p・穴 0.15p）を置く。
# 角通し: 小さな正方形（辺 c/2）を縦横にまっすぐ並べる。マスの大きさ c。
# p・c = 幅 / (2 × 密度)。既定の密度は 2（1 つのタイルに横 4 つ）。ドット絵はドットの中心で決める。
# 鹿の子のドット絵は粒を半ドットずらして、粒の真ん中をドットの中心に置く（16 px でも 3 × 3 の粒に 1 ドットの穴が残り、
# 斜めのとなりの粒とくっつかない）。
GYOGI_R = 0.4
KANOKO_HALF = 0.4
KANOKO_HOLE = 0.15


def _diag_lattice(width: float, density: int):
    p = width / (2 * density)
    return p, [(i * p, j * p) for j in range(-1, 2 * density + 2) for i in range(-1, 2 * density + 2) if (i + j) % 2 == 0]


def gyogi_vector(width: float, line: float, density: int):
    p, centers = _diag_lattice(width, density)
    return width, width, [("circle", cx, cy, GYOGI_R * p, FG) for cx, cy in centers]


def _diag_offset(size: int, density: int, reps: int, shift: float = 0.0):
    """いちばん近い点（斜めの格子）からの位置 (dx, dy) と間隔 p。shift は点の位置を右下へずらす量（ドット）。"""
    p = size / (2 * density)
    x, y = _grid(size, reps)
    x, y = x - shift, y - shift
    u, v = (x - y) / (2 * p), (x + y) / (2 * p)           # 斜めの格子の番号（整数の所に点）
    cu, cv = np.floor(u + 0.5), np.floor(v + 0.5)
    cx, cy = (cu + cv) * p, (cv - cu) * p
    return x - cx, y - cy, p


def gyogi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "行儀")
    dx, dy, p = _diag_offset(size, density, reps)
    return (np.hypot(dx, dy) < GYOGI_R * p).astype(np.uint8)


def kanoko_vector(width: float, line: float, density: int):
    p, centers = _diag_lattice(width, density)
    h, k = KANOKO_HALF * p, KANOKO_HOLE * p
    prims = []
    for cx, cy in centers:
        prims += [("rect", cx - h, cy - h, 2 * h, 2 * h, FG), ("rect", cx - k, cy - k, 2 * k, 2 * k, BG)]
    return width, width, prims


def kanoko_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "鹿の子")
    dx, dy, p = _diag_offset(size, density, reps, shift=0.5)       # 粒の真ん中をドットの中心にする（穴が 1 ドットで描ける）
    cheb = np.maximum(np.abs(dx), np.abs(dy))
    return ((cheb < KANOKO_HALF * p) & (cheb > KANOKO_HOLE * p)).astype(np.uint8)


def kakudoshi_vector(width: float, line: float, density: int):
    c = width / (2 * density)
    return width, width, [("rect", (i + 0.25) * c, (j + 0.25) * c, c / 2, c / 2, FG)
                          for j in range(2 * density) for i in range(2 * density)]


def kakudoshi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "角通し")
    c = size / (2 * density)
    x, y = _grid(size, reps)
    lx, ly = np.mod(x, c) / c, np.mod(y, c) / c
    return ((lx > 0.25) & (lx < 0.75) & (ly > 0.25) & (ly < 0.75)).astype(np.uint8)


# ---------------------------------------------------------------- 八角形と四角形（イスラム幾何学）
# 正八角形を正方形の格子（間隔 p）に並べ、八角形のあいだの、45° 回した小さな正方形（菱形）を置く。
# 八角形は中心から辺まで h = p/2 − g/2（g = p/8 は八角形どうしの隙間）。斜めの辺も中心から h（|dx| + |dy| < h√2）。
# 格子の角に置く小さな正方形は、八角形の斜めの辺から g 離す（|dx| + |dy| < p − h√2 − g）。
# タイルは 2p の正方形（p = 幅 / (2 × 密度)）。ドット絵はドットの中心で決める。
# 16 px（p = 8）では八角形と正方形の角が斜めに触れて隙間が切れるので、ドット絵は 32 px から（`min_pixel`）。
OCTAGON_GAP = 1 / 8


def _octagon_sizes(p: float):
    g = OCTAGON_GAP * p
    h = p / 2 - g / 2
    return h, h * math.sqrt(2), p - h * math.sqrt(2) - g


def octagon_vector(width: float, line: float, density: int):
    p = width / (2 * density)
    h, k, r = _octagon_sizes(p)
    e = k - h                                     # 八角形の角の位置（中心から、縦・横の辺の端まで）
    prims = []
    for j in range(-1, 2 * density + 2):
        for i in range(-1, 2 * density + 2):
            cx, cy = i * p, j * p
            prims.append(("poly", [(cx + e, cy - h), (cx + h, cy - e), (cx + h, cy + e), (cx + e, cy + h),
                                   (cx - e, cy + h), (cx - h, cy + e), (cx - h, cy - e), (cx - e, cy - h)], FG))
            qx, qy = cx + p / 2, cy + p / 2
            prims.append(("poly", [(qx, qy - r), (qx + r, qy), (qx, qy + r), (qx - r, qy)], FG))
    return width, width, prims


def octagon_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "八角形と四角形")
    p = size / (2 * density)
    h, k, r = _octagon_sizes(p)
    x, y = _grid(size, reps)
    dx = np.mod(x + p / 2, p) - p / 2
    dy = np.mod(y + p / 2, p) - p / 2
    octa = (np.abs(dx) < h) & (np.abs(dy) < h) & (np.abs(dx) + np.abs(dy) < k)
    qx = np.mod(x, p) - p / 2
    qy = np.mod(y, p) - p / 2
    square = np.abs(qx) + np.abs(qy) < r
    return (octa | square).astype(np.uint8)


# ---------------------------------------------------------------- ヘリンボーン（杉綾）
# 2 本ずつずらす綾織り（2/2 の綾）の斜めの筋を、4 本ごとに向きを逆にした織り方（魚の骨・杉の葉の形）。
# 向きを変える所では筋を 2 本分ずらして、山形（ジグザグ）ではなく切れ目のある杉綾にする。
# 経糸は柄の色・緯糸は地の色。8 × 4 本で 1 回分（タイルは 8 × 8 本）。糸の太さ c = 幅 / (8 × 密度)。
def _herringbone_cells(n: int) -> np.ndarray:
    i = np.arange(n)
    x, y = i[None, :], i[:, None]
    first = (x % 8) < 4
    mx = np.where(first, x % 8, 7 - x % 8 + 2)              # 4 本ごとに折り返し、折り返す所で筋を半分ずらす（杉綾の切れ目）
    return (np.mod(mx + y, 4) < 2).astype(np.uint8)


def herringbone_vector(width: float, line: float, density: int):
    n = 8 * density
    c = width / n
    cells = _herringbone_cells(n)
    prims = []
    for yy in range(n):
        for xx in range(n):
            if cells[yy, xx]:
                prims.append(("rect", xx * c, yy * c, c, c, FG))
    return width, width, prims


def herringbone_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "ヘリンボーン")
    c = size // (8 * density)
    cells = _herringbone_cells(8 * density * reps)
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


# ---------------------------------------------------------------- アーガイル
# 縦長のひし形（横 P・縦 2P。辺は 2:1 の傾き）を市松に塗り分け、ひし形の真ん中を通る細い斜めの線を重ねる。
# 線は塗りの色を入れ替えて描く（柄のひし形の上では地の色・地のひし形の上では柄の色）。
# s1 = x − y/2・s2 = x + y/2 で、ひし形の境は s1・s2 が P の倍数の所、線は P/2 + kP の所。タイルは 2P の正方形（P = 幅 / (2 × 密度)）。
# ドット絵の線は 1 ドット（`_draw_line`）。ベクターの線の太さは `line`（既定はタイルの幅の 1%）。
# 16 px（P = 8）では線がひし形を細かく切って形が残らないので、ドット絵は 32 px から（`min_pixel`）。
def argyle_vector(width: float, line: float, density: int):
    P = width / (2 * density)
    n = 2 * density
    prims = []
    for a in range(-n - 2, 2 * n + 3):
        for b in range(-2, 2 * n + 3):
            s1, s2 = a * P, b * P
            if (a + b) % 2 == 0:
                pts = [(s1, s2), (s1 + P, s2), (s1 + P, s2 + P), (s1, s2 + P)]
                prims.append(("poly", [((u + v) / 2, v - u) for u, v in pts], FG))
    for a in range(-n - 2, 2 * n + 3):              # 線: 1 つのひし形を通る分ごとに、下の色と逆の色で
        for b in range(-2, 2 * n + 3):
            c = BG if (a + b) % 2 == 0 else FG
            s1 = (a + 0.5) * P
            for (u0, v0), (u1, v1) in (((s1, b * P), (s1, (b + 1) * P)), ((b * P, s1), ((b + 1) * P, s1))):
                prims.append(("line", (u0 + v0) / 2, v0 - u0, (u1 + v1) / 2, v1 - u1, line, c))
    return width, width, prims


def argyle_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "アーガイル")
    P = size // (2 * density)
    N = size * reps
    x, y = _grid(size, reps)
    fill = ((np.floor((x - y / 2) / P) + np.floor((x + y / 2) / P)) % 2 == 0)
    lines = np.zeros((N, N), np.uint8)
    for i in range(N // P):
        x0 = i * P + P // 2
        _draw_line(lines, x0, 0, x0 + N // 2, N)
        _draw_line(lines, x0, 0, x0 - N // 2, N)
    return (fill ^ (lines == FG)).astype(np.uint8)


# ---------------------------------------------------------------- 毘沙門亀甲
# 亀甲（左右の辺が縦の六角形）を 3 つ、1 つの角で触れ合うようにまとめて、内側の線を取ったＹの字の形をすき間なく並べる。
# 六角形の位置は斜めの座標 (q, r)（r が段・中心は x = 2w(q + r/2)・y = r(2hl + dy)）。色 (q − r) mod 3 が 0 の六角形 A に、
# 右のとなり A + (1, 0) と右下のとなり A + (0, 1) を足した 3 つを 1 組にする（どの六角形もちょうど 1 つの組に入る）。
# 組の違う六角形のあいだの辺だけを描く。くり返しは横に六角形 3 つ・縦に 2 段。
# ベクターは正六角形（辺 s: w = s√3/2・dy = hl = s/2。タイルは横 3√3 s・縦 6s（縦に 2 回）で、正方形にはならない）。
# ドット絵は斜めの辺を 2:1 の傾きに置き換える（w = 2m・dy = m・hl = m。タイルは 12m の正方形 = 横 1 回・縦 2 回。m = size / (12 × 密度)）。
# 48 px より小さいと六角形が小さすぎるので、ドット絵は 48 px から（`min_pixel`）。
HEX_DIRS = ((1, -1), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1))     # 辺 k（上から時計回り）の向こうのとなり


def _trio(q: int, r: int):
    c = (q - r) % 3
    return (q, r) if c == 0 else (q - 1, r) if c == 1 else (q, r - 1)


def _bishamon_segments(w: float, dy: float, hl: float, ncol: int, nrow: int):
    segs, seen = [], set()
    for r in range(-2, nrow + 3):
        for qq in range(-ncol - 4, ncol + 4):
            q = qq - r // 2
            cx, cy = 2 * w * (q + r / 2), r * (2 * hl + dy)
            if not (-3 * w <= cx <= 2 * w * ncol + 3 * w):
                continue
            edges = _edges(_hexagon(cx, cy, w, dy, hl))
            for k, (dq, dr) in enumerate(HEX_DIRS):
                if _trio(q, r) == _trio(q + dq, r + dr):
                    continue
                e = edges[k]
                a0, a1 = (round(e[0], 6), round(e[1], 6)), (round(e[2], 6), round(e[3], 6))
                key = (a0, a1) if a0 <= a1 else (a1, a0)
                if key not in seen:
                    seen.add(key)
                    segs.append(e)
    return segs


def bishamon_vector(width: float, line: float, density: int):
    s = width / (3 * math.sqrt(3) * density)
    w = s * math.sqrt(3) / 2
    segs = _bishamon_segments(w, s / 2, s / 2, 3 * density, 4 * density)
    return width, 6 * s * density, [("line", *e, line, FG) for e in segs]


def bishamon_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 12 * density, "毘沙門亀甲")
    m = size // (12 * density)
    out = np.zeros((size * reps, size * reps), np.uint8)
    n = 3 * density * reps
    for x0, y0, x1, y1 in _bishamon_segments(2 * m, m, m, n, 4 * density * reps):
        _draw_line(out, int(x0) + m, int(y0) + m, int(x1) + m, int(y1) + m)
    return out


# ---------------------------------------------------------------- 襷（二重の菱格子）
# 45° の斜めの線を交差させた格子（襷・菱格子）。線は 2 本ずつ（太さ t・あいだ t。t = P/8）。
# u = x − y・v = x + y で、線は u・v が P の倍数の所から始まる（ドットの中心では u・v が整数なので、境を 0.5 ずらす）。
# タイルは P の正方形を 2 × 2（P = 幅 / (2 × 密度)）。16 px（P = 8）では 2 本の線がつぶれるので、ドット絵は 32 px から（`min_pixel`）。
TASUKI_BANDS = ((0, 1), (2, 3))       # P/8 を単位にした (始め, 終わり)


def tasuki_vector(width: float, line: float, density: int):
    P = width / (2 * density)
    t = P / 8
    n = 2 * density
    lo, hi = -2 * P * (n + 2), 2 * P * (2 * n + 2)
    prims = []
    for k in range(-n - 2, 2 * n + 3):
        for a, b in TASUKI_BANDS:
            u0 = 0.5 + k * P + a * t
            prims.append(("poly", _uv_rect(u0, u0 + (b - a) * t, lo, hi), FG))
            prims.append(("poly", _uv_rect(lo, hi, u0, u0 + (b - a) * t), FG))
    return width, width, prims


def tasuki_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "襷")
    P = size // (2 * density)
    t = P / 8
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    for w in (x - y - 0.5, x + y - 0.5):
        f = np.mod(w, P) / t
        for a, b in TASUKI_BANDS:
            out |= (f >= a) & (f < b)
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 滝縞・よろけ縞・山道
# 滝縞: 太さを 4・3・2・1 と細くしていく縦の縞（流れ落ちる滝に見立てる）。u = C/16（C = 幅 / 密度）を単位に、
# 縞は 0〜4・5〜8・9〜11・12〜13、残りは地。
# よろけ縞: ゆらゆらと揺れる縦の縞。縞の真ん中が x = kS + A sin(2π y / (2S))（A = S/6）、太さ S/2。S = 幅 / (2 × 密度)。
# 山道: 山の形（45°）に折れ曲がる横の縞。横に P ごとに山と谷、縦に P/2 ごとに縞と地（太さ P/4 ずつ）。P = 幅 / (2 × 密度)。
TAKIJIMA_BANDS = ((0, 4), (5, 8), (9, 11), (12, 13))
YOROKE_A = 1 / 6


def takijima_vector(width: float, line: float, density: int):
    C = width / density
    u = C / 16
    return width, width, [("rect", k * C + a * u, 0, (b - a) * u, width, FG)
                          for k in range(density) for a, b in TAKIJIMA_BANDS]


def takijima_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "滝縞")
    C = size // density
    x, y = _grid(size, reps)
    f = np.mod(x, C) / (C / 16)
    out = np.zeros(x.shape, bool)
    for a, b in TAKIJIMA_BANDS:
        out |= (f >= a) & (f < b)
    return out.astype(np.uint8)


def _yoroke_center(y, S: float):
    return S * YOROKE_A * np.sin(math.pi * y / S)


def yoroke_vector(width: float, line: float, density: int):
    S = width / (2 * density)
    ys = -S + np.arange(24 * (2 * density + 2) + 1) * (S / 12)
    off = _yoroke_center(ys, S)
    prims = []
    for k in range(-1, 2 * density + 1):
        left = [(float(k * S + o), float(y)) for y, o in zip(ys, off)]
        right = [(float(k * S + S / 2 + o), float(y)) for y, o in zip(ys[::-1], off[::-1])]
        prims.append(("poly", left + right, FG))
    return width, width, prims


def yoroke_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "よろけ縞")
    S = size / (2 * density)
    x, y = _grid(size, reps)
    return (np.mod(x - _yoroke_center(y, S), S) < S / 2).astype(np.uint8)


def yamamichi_vector(width: float, line: float, density: int):
    P = width / (2 * density)
    H = P / 2
    n = 2 * density
    prims = []
    for j in range(-2, 2 * n + 2):
        top = j * H
        pts = []
        for i in range(-1, n + 2):          # 山の頂（x = iP + P/2・上）と谷（x = iP・下）を結ぶ
            pts += [(i * P, top + P / 2), (i * P + P / 2, top)]
        bottom = [(x, y + H / 2) for x, y in pts[::-1]]
        prims.append(("poly", pts + bottom, FG))
    return width, width, prims


def yamamichi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "山道")
    P = size / (2 * density)
    H = P / 2
    x, y = _grid(size, reps)
    hill = np.abs(np.mod(x, P) - P / 2)          # 頂からの横の距離（頂で 0・谷で P/2）
    return (np.mod(y - hill, H) < H / 2).astype(np.uint8)


# ---------------------------------------------------------------- 鮫（江戸小紋）
# 細かい点を、重なった扇の形（青海波と同じ円の並び）の弧に沿って並べた江戸小紋。輪の線は描かず、点の並びだけで扇の形が見える。
# 円の半径 R = 幅 / 2（タイルは青海波と同じ横 2R・縦 2R）。1 つの円に点の輪を SAME_RINGS 個（半径 R (k + 0.5) / 輪の数）、
# 輪の上の点は、点どうしの間隔が輪と輪の間隔に近くなる数だけ等しく並べる。点の半径は輪の間隔の SAME_DOT 倍。
# 下の段の円に少しでも隠れる点は描かない（どの円でも同じ点が残る。欠けた点を作らない）。
# 点が細かいので、ドット絵は 48 px から（`min_pixel`）。
SAME_RINGS = 4
SAME_DOT = 0.3


def _same_dots(R: float):
    """1 つの円の中で見える点の位置（円の中心から）と点の半径。"""
    g = R / SAME_RINGS
    rd = SAME_DOT * g
    lower = [(dx, dy) for dy, dxs in ((R / 2, (-R, R)), (R, (-2 * R, 0, 2 * R)), (1.5 * R, (-3 * R, -R, R, 3 * R)))
             for dx in dxs]                                    # 後から描く（下の段の）円の中心
    out = []
    for k in range(SAME_RINGS):
        r = g * (k + 0.5)
        n = max(3, int(round(2 * math.pi * r / g)))
        for a in range(n):
            t = 2 * math.pi * (a + 0.5) / n - math.pi / 2
            px, py = r * math.cos(t), r * math.sin(t)
            if all(math.hypot(px - dx, py - dy) >= R + rd for dx, dy in lower):
                out.append((px, py))
    return out, rd


def same_vector(width: float, line: float, density: int, reps: int = 1):
    R = width / 2
    dots, rd = _same_dots(R)
    prims = []
    rows = int(math.ceil(width * reps / (R / 2)))
    for j in range(-2, rows + 3):
        y = j * R / 2
        off = R if j % 2 else 0.0
        for i in range(-1, reps + 2):
            cx = i * 2 * R + off
            prims += [("circle", cx + px, y + py, rd, FG) for px, py in dots]
    return width * reps, width * reps, prims


def same_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4, "鮫")
    R = size / 2
    dots, rd = _same_dots(R)
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    for px, py in dots:
        # この点を持つ円のうち、いちばん近い物（円は横 2R・縦 R ごと、それを (R, R/2) ずらした物も）
        for ox, oy in ((0.0, 0.0), (R, R / 2)):
            dx = np.mod(x - px - ox + R, 2 * R) - R
            dy = np.mod(y - py - oy + R / 2, R) - R / 2
            out |= np.hypot(dx, dy) < rd
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 井桁・十字絣
# 井桁: 井戸の枠の「井」の形。十字絣: 小さな十字。どちらも絣（かすり）の柄として、マス C に 1 つずつ置き、1 段おきに横に C/2 ずらす。
# u = C/8 を単位に、井桁は縦の棒 2〜3・5〜6（上下 1〜7）と横の棒 2〜3・5〜6（左右 1〜7）、十字は 3〜5 の太さで 1〜7 の長さ。
# C = 幅 / (2 × 密度)。タイルは 2C の正方形。
IGETA_BARS = ((2, 3), (5, 6))
JUJI_BARS = ((3, 5),)


def _kasuri_vector(width: float, density: int, bars):
    C = width / (2 * density)
    u = C / 8
    prims = []
    for j in range(2 * density):
        off = C / 2 if j % 2 else 0.0
        for i in range(-1, 2 * density + 1):
            x, y = i * C + off, j * C
            for a, b in bars:
                prims.append(("rect", x + a * u, y + u, (b - a) * u, 6 * u, FG))
                prims.append(("rect", x + u, y + a * u, 6 * u, (b - a) * u, FG))
    return width, width, prims


def _kasuri_pixel(size: int, density: int, reps: int, bars, name: str):
    _check_step(size, 16 * density, name)
    C = size // (2 * density)
    u = C / 8
    x, y = _grid(size, reps)
    off = np.where(np.floor(y / C) % 2 == 1, C / 2, 0.0)
    lx, ly = np.mod(x - off, C) / u, np.mod(y, C) / u
    out = np.zeros(x.shape, bool)
    for a, b in bars:
        out |= (lx > a) & (lx < b) & (ly > 1) & (ly < 7)
        out |= (ly > a) & (ly < b) & (lx > 1) & (lx < 7)
    return out.astype(np.uint8)


def igeta_vector(width: float, line: float, density: int):
    return _kasuri_vector(width, density, IGETA_BARS)


def igeta_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    return _kasuri_pixel(size, density, reps, IGETA_BARS, "井桁")


def juji_vector(width: float, line: float, density: int):
    return _kasuri_vector(width, density, JUJI_BARS)


def juji_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    return _kasuri_pixel(size, density, reps, JUJI_BARS, "十字絣")


# ---------------------------------------------------------------- ギンガムチェック・ダイヤモンド・ツイル（織物の組織）
# ギンガム: 経糸と緯糸を 8 本ずつ 2 色にして、平織り（1 本ずつ交互に上下）で織った形。同じ色どうしが交わる所は無地、
# 違う色が交わる所は 1 本ずつの市松（細かい網目）になる。16 × 16 本で 1 回分。
# ダイヤモンド・ツイル: 2/2 の綾を、横と縦に 4 本ごとに折り返した組織（ひし形が並ぶ）。経糸は柄・緯糸は地。8 × 8 本で 1 回分。
# 糸の太さ c = 幅 / (本数 × 密度)。
def _gingham_cells(n: int) -> np.ndarray:
    i = np.arange(n)
    warp = ((i % 16) < 8).astype(np.uint8)[None, :]
    weft = ((i % 16) < 8).astype(np.uint8)[:, None]
    top = (i[None, :] + i[:, None]) % 2 == 0
    return np.where(top, warp, weft).astype(np.uint8)


def _diamond_twill_cells(n: int) -> np.ndarray:
    i = np.arange(n)
    m = np.where((i % 8) < 4, i % 8, 7 - i % 8)
    return (np.mod(m[None, :] + m[:, None], 4) < 2).astype(np.uint8)


def _cells_vector(width: float, cells: np.ndarray):
    n = cells.shape[0]
    c = width / n
    prims = []
    for yy in range(n):
        x = 0
        while x < n:
            if cells[yy, x]:
                e = x
                while e < n and cells[yy, e]:
                    e += 1
                prims.append(("rect", x * c, yy * c, (e - x) * c, c, FG))
                x = e
            else:
                x += 1
    return width, width, prims


def gingham_vector(width: float, line: float, density: int):
    return _cells_vector(width, _gingham_cells(16 * density))


def gingham_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "ギンガムチェック")
    c = size // (16 * density)
    cells = _gingham_cells(16 * density * reps)
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


def diamond_twill_vector(width: float, line: float, density: int):
    return _cells_vector(width, _diamond_twill_cells(8 * density))


def diamond_twill_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "ダイヤモンド・ツイル")
    c = size // (8 * density)
    cells = _diamond_twill_cells(8 * density * reps)
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


# ---------------------------------------------------------------- ケルトのキーパターン
# メアンダーの鍵（`MEANDER_KEY`。8 × 8 マス）を 45° 回して並べた形（ケルトの写本や石の十字架に見られる、斜めに走る鍵の文様）。
# u = x − y・v = x + y で、マスの大きさ c（u・v で測る）の格子に鍵のマスを置く。タイルは 8c の正方形（c = 幅 / (8 × 密度)）。
# ドットの中心では u・v が整数なので、マスの境を 0.5 ずらす。16 px（c = 2）ではマスが 2 ドットしかなく線が切れるので、ドット絵は 32 px から（`min_pixel`）。
def celtic_key_vector(width: float, line: float, density: int):
    c = width / (8 * density)
    n = len(MEANDER_KEY)
    prims = []
    for a in range(-n * density - 8, 2 * n * density + 8):
        for b in range(-8, 2 * n * density + 8):
            if MEANDER_CELLS[b % n, a % n]:
                u0, v0 = 0.5 + a * c, 0.5 + b * c
                pts = _uv_rect(u0, u0 + c, v0, v0 + c)
                if any(-c <= px <= width + c and -c <= py <= width + c for px, py in pts):
                    prims.append(("poly", pts, FG))
    return width, width, prims


def celtic_key_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "ケルトのキーパターン")
    c = size // (8 * density)
    n = len(MEANDER_KEY)
    x, y = _grid(size, reps)
    a = (np.floor((x - y - 0.5) / c) % n).astype(np.intp)
    b = (np.floor((x + y - 0.5) / c) % n).astype(np.intp)
    return MEANDER_CELLS[b, a].astype(np.uint8)


# ---------------------------------------------------------------- 花菱・入子菱・雪輪・霰
# 花菱・雪輪・霰は形が細かいので、ドット絵は 32 px から（`min_pixel`）。
# どれも、斜め 45° の格子（間隔 p の格子の、i + j が偶数の所。行儀と同じ）に 1 つずつ置く。p = 幅 / (2 × 密度)。
# 花菱: 4 枚の花びら（だ円）を上下左右に置いた、ひし形の花。花びらの中心は花の中心から 0.32p、だ円の半径は 0.26p（外向き）と 0.15p。
# 入子菱: ひし形の中にひし形を入れ子にした形。中心からの距離 f = (|dx| + |dy|) / p で、0〜0.15・0.3〜0.45・0.6〜0.8 が柄（16 px は輪が切れるので 32 px から）。
# 雪輪: 雪の結晶を円く表した形。半径 0.5p の円から、縁の 6 か所を半径 0.16p の円で削る。
# 霰: 大きさの違う点を散らした江戸小紋。タイルの中の決まった 8 か所に、決まった大きさの点を置く（格子は使わない）。
HANABISHI_OFF = 0.32
HANABISHI_AXES = (0.26, 0.15)
IREKO_BANDS = ((0.0, 0.15), (0.3, 0.45), (0.6, 0.8))
YUKIWA_R = 0.5
YUKIWA_NOTCH = 0.16
ARARE_DOTS = ((0.12, 0.15, 0.08), (0.55, 0.08, 0.055), (0.80, 0.35, 0.085), (0.35, 0.45, 0.065),
              (0.66, 0.68, 0.055), (0.15, 0.75, 0.085), (0.45, 0.90, 0.045), (0.88, 0.86, 0.05))


def _ellipse(cx: float, cy: float, rx: float, ry: float, steps: int = 32):
    return [(cx + rx * math.cos(2 * math.pi * k / steps), cy + ry * math.sin(2 * math.pi * k / steps)) for k in range(steps)]


def hanabishi_vector(width: float, line: float, density: int):
    p, centers = _diag_lattice(width, density)
    o, (ra, rb) = HANABISHI_OFF * p, HANABISHI_AXES
    prims = []
    for cx, cy in centers:
        prims += [("poly", _ellipse(cx + o, cy, ra * p, rb * p), FG), ("poly", _ellipse(cx - o, cy, ra * p, rb * p), FG),
                  ("poly", _ellipse(cx, cy + o, rb * p, ra * p), FG), ("poly", _ellipse(cx, cy - o, rb * p, ra * p), FG)]
    return width, width, prims


def hanabishi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "花菱")
    dx, dy, p = _diag_offset(size, density, reps)
    o, (ra, rb) = HANABISHI_OFF * p, HANABISHI_AXES
    out = np.zeros(dx.shape, bool)
    for ex, ey, rx, ry in ((o, 0, ra, rb), (-o, 0, ra, rb), (0, o, rb, ra), (0, -o, rb, ra)):
        out |= ((dx - ex) / (rx * p)) ** 2 + ((dy - ey) / (ry * p)) ** 2 < 1
    return out.astype(np.uint8)


def irekobishi_vector(width: float, line: float, density: int):
    p, centers = _diag_lattice(width, density)
    prims = []
    for cx, cy in centers:
        for a, b in IREKO_BANDS[::-1]:          # 外の輪から（内の輪で地を空けて、その中を塗る）
            prims.append(("poly", [(cx, cy - b * p), (cx + b * p, cy), (cx, cy + b * p), (cx - b * p, cy)], FG))
            if a > 0:
                prims.append(("poly", [(cx, cy - a * p), (cx + a * p, cy), (cx, cy + a * p), (cx - a * p, cy)], BG))
    return width, width, prims


def irekobishi_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 8 * density, "入子菱")
    dx, dy, p = _diag_offset(size, density, reps)
    f = (np.abs(dx) + np.abs(dy)) / p
    out = np.zeros(f.shape, bool)
    for a, b in IREKO_BANDS:
        out |= (f >= a) & (f < b)
    return out.astype(np.uint8)


def _yukiwa_notches(r: float, k: float):
    return [(r * math.cos(math.pi / 2 + i * math.pi / 3), r * math.sin(math.pi / 2 + i * math.pi / 3)) for i in range(6)], k


def yukiwa_vector(width: float, line: float, density: int):
    p, centers = _diag_lattice(width, density)
    notches, k = _yukiwa_notches(YUKIWA_R * p, YUKIWA_NOTCH * p)
    prims = []
    for cx, cy in centers:
        prims.append(("circle", cx, cy, YUKIWA_R * p, FG))
        prims += [("circle", cx + nx, cy + ny, k, BG) for nx, ny in notches]
    return width, width, prims


def yukiwa_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 4 * density, "雪輪")
    dx, dy, p = _diag_offset(size, density, reps)
    notches, k = _yukiwa_notches(YUKIWA_R * p, YUKIWA_NOTCH * p)
    out = np.hypot(dx, dy) < YUKIWA_R * p
    for nx, ny in notches:
        out &= np.hypot(dx - nx, dy - ny) >= k
    return out.astype(np.uint8)


def arare_vector(width: float, line: float, density: int):
    T = width / density
    prims = []
    for j in range(-1, density + 1):
        for i in range(-1, density + 1):
            prims += [("circle", (i + fx) * T, (j + fy) * T, fr * T, FG) for fx, fy, fr in ARARE_DOTS]
    return width, width, prims


def arare_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 16 * density, "霰")
    T = size / density
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    for fx, fy, fr in ARARE_DOTS:
        dx = np.mod(x - fx * T + T / 2, T) - T / 2
        dy = np.mod(y - fy * T + T / 2, T) - T / 2
        out |= np.hypot(dx, dy) < fr * T
    return out.astype(np.uint8)


# ---------------------------------------------------------------- 翁格子・ウィンドウペン
# 翁格子: 太い格子の中に細い格子を入れた形（太い線を翁、細い線を孫に見立てる）。マス C の中で u = C/16 を単位に、
# 太い線 0〜2、細い線 6〜7・11〜12（あいだはどれも 4u）。C = 幅 / 密度。
# ウィンドウペン: 窓ガラスの桟のような細い線の格子（太さ u = C/16）。
OKINA_BANDS = ((0, 2), (6, 7), (11, 12))
WINDOWPANE_BANDS = ((0, 1),)


def _lattice_vector(width: float, density: int, bands):
    C = width / density
    u = C / 16
    prims = []
    for k in range(density):
        for a, b in bands:
            prims.append(("rect", k * C + a * u, 0, (b - a) * u, width, FG))
            prims.append(("rect", 0, k * C + a * u, width, (b - a) * u, FG))
    return width, width, prims


def _lattice_pixel(size: int, density: int, reps: int, bands, name: str):
    _check_step(size, 16 * density, name)
    C = size // density
    x, y = _grid(size, reps)
    out = np.zeros(x.shape, bool)
    for t in (np.mod(x, C) / (C / 16), np.mod(y, C) / (C / 16)):
        for a, b in bands:
            out |= (t >= a) & (t < b)
    return out.astype(np.uint8)


def okina_vector(width: float, line: float, density: int):
    return _lattice_vector(width, density, OKINA_BANDS)


def okina_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    return _lattice_pixel(size, density, reps, OKINA_BANDS, "翁格子")


def windowpane_vector(width: float, line: float, density: int):
    return _lattice_vector(width, density, WINDOWPANE_BANDS)


def windowpane_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    return _lattice_pixel(size, density, reps, WINDOWPANE_BANDS, "ウィンドウペン")


# ---------------------------------------------------------------- グレンチェック
# 2/2 の綾織りで、経糸・緯糸を「4 本ずつ 2 色」を 3 回（千鳥格子の所）と「2 本ずつ 2 色」を 6 回（細い筋の所）並べた形。
# 48 × 48 本で 1 回分（糸の太さ c = 幅 / (48 × 密度)）。ドット絵は 48 の倍数（48 px で 1 本 1 ドット）。
def _glen_cells(n: int) -> np.ndarray:
    i = np.arange(n)
    k = i % 48
    seq = np.where(k < 24, (k % 8) < 4, (k % 4) < 2).astype(np.uint8)
    top = np.mod(i[None, :] - i[:, None], 4) < 2
    return np.where(top, seq[None, :], seq[:, None]).astype(np.uint8)


def glen_vector(width: float, line: float, density: int):
    # 糸が細く、幅が整数の画素にならないので、横に続くマスをまとめずに 1 つずつ描く（まとめると、高解像度の PNG で
    # 四角の端の丸め方がタイルの並べ方によって変わり、つなぎ目がずれる）
    # （位置は xx × 幅 / 本数 の順に計算して、くり返した所でも同じ値になるようにする）
    cells = _glen_cells(48 * density)
    n = cells.shape[0]
    return width, width, [("rect", float(xx) * width / n, float(yy) * width / n, width / n, width / n, FG)
                          for yy, xx in zip(*np.nonzero(cells))]


def glen_pixel(size: int, dot_line: int, density: int, reps: int = 1):
    _check_step(size, 48 * density, "グレンチェック")
    c = size // (48 * density)
    cells = _glen_cells(48 * density * reps)
    return np.repeat(np.repeat(cells, c, axis=0), c, axis=1).astype(np.uint8)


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
    "uroko": Motif("uroko", _repeatable(uroko_vector), uroko_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "kikko": Motif("kikko", _repeatable(kikko_vector), kikko_pixel, 1, 1.5, "1 つのタイルに横・縦に何回くり返すか", 16,
                   min_pixel=32),
    "kagome": Motif("kagome", _repeatable(kagome_vector), kagome_pixel, 1, 1.0, "1 つのタイルに横・縦に何回くり返すか", 4),
    "tatewaku": Motif("tatewaku", _repeatable(tatewaku_vector), tatewaku_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "yagasuri": Motif("yagasuri", _repeatable(yagasuri_vector), yagasuri_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "ajiro": Motif("ajiro", _repeatable(ajiro_vector), ajiro_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "higaki": Motif("higaki", _repeatable(higaki_vector), higaki_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "hishi": Motif("hishi", _repeatable(hishi_vector), hishi_pixel, 1, 1.5, "1 つのタイルに横・縦に何回くり返すか", 4,
                  min_pixel=32),
    "wachigai": Motif("wachigai", _repeatable(wachigai_vector), wachigai_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 2),
    "komochi": Motif("komochi", _repeatable(komochi_vector), komochi_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "amime": Motif("amime", _repeatable(amime_vector), amime_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "chidori": Motif("chidori", _repeatable(chidori_vector), chidori_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8),
    "spiral": Motif("spiral", _repeatable(spiral_vector), spiral_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "hexagram": Motif("hexagram", _repeatable(hexagram_vector), hexagram_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "star": Motif("star", _repeatable(star_vector), star_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "celtic": Motif("celtic", _repeatable(celtic_vector), celtic_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "mimasu": Motif("mimasu", _repeatable(mimasu_vector), mimasu_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "sankuzushi": Motif("sankuzushi", _repeatable(sankuzushi_vector), sankuzushi_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "matsukawabishi": Motif("matsukawabishi", _repeatable(matsukawabishi_vector), matsukawabishi_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "fundo": Motif("fundo", _repeatable(fundo_vector), fundo_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "gyogi": Motif("gyogi", _repeatable(gyogi_vector), gyogi_pixel, 2, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "kanoko": Motif("kanoko", _repeatable(kanoko_vector), kanoko_pixel, 2, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "kakudoshi": Motif("kakudoshi", _repeatable(kakudoshi_vector), kakudoshi_pixel, 2, None, "1 つのタイルに横・縦に何回くり返すか", 8),
    "octagon": Motif("octagon", _repeatable(octagon_vector), octagon_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16,
                     min_pixel=32),
    "herringbone": Motif("herringbone", _repeatable(herringbone_vector), herringbone_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8),
    "argyle": Motif("argyle", _repeatable(argyle_vector), argyle_pixel, 1, 1.0, "1 つのタイルに横・縦に何回くり返すか", 4,
                    min_pixel=32),
    "bishamon": Motif("bishamon", _repeatable(bishamon_vector), bishamon_pixel, 1, 1.5, "1 つのタイルに横・縦に何回くり返すか", 12, min_pixel=48),
    "tasuki": Motif("tasuki", _repeatable(tasuki_vector), tasuki_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16,
                    min_pixel=32),
    "takijima": Motif("takijima", _repeatable(takijima_vector), takijima_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "yoroke": Motif("yoroke", _repeatable(yoroke_vector), yoroke_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4),
    "yamamichi": Motif("yamamichi", _repeatable(yamamichi_vector), yamamichi_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8),
    "same": Motif("same", same_vector, same_pixel, 1, None, "密度は使わない（円の大きさはタイルの幅で決まる）", 4,
                  density_is_count=True, min_pixel=48),
    "igeta": Motif("igeta", _repeatable(igeta_vector), igeta_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "juji": Motif("juji", _repeatable(juji_vector), juji_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "gingham": Motif("gingham", _repeatable(gingham_vector), gingham_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "diamond_twill": Motif("diamond_twill", _repeatable(diamond_twill_vector), diamond_twill_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8),
    "celtic_key": Motif("celtic_key", _repeatable(celtic_key_vector), celtic_key_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8, min_pixel=32),
    "hanabishi": Motif("hanabishi", _repeatable(hanabishi_vector), hanabishi_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4, min_pixel=32),
    "irekobishi": Motif("irekobishi", _repeatable(irekobishi_vector), irekobishi_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 8,
                        min_pixel=32),
    "yukiwa": Motif("yukiwa", _repeatable(yukiwa_vector), yukiwa_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 4, min_pixel=32),
    "arare": Motif("arare", _repeatable(arare_vector), arare_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16, min_pixel=32),
    "okina": Motif("okina", _repeatable(okina_vector), okina_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "windowpane": Motif("windowpane", _repeatable(windowpane_vector), windowpane_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 16),
    "glen": Motif("glen", _repeatable(glen_vector), glen_pixel, 1, None, "1 つのタイルに横・縦に何回くり返すか", 48, min_pixel=48),
}
