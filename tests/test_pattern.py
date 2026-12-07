"""Pattern App（文様）のテスト: つなぎ目が合うか・小さくして形が残るか・SVG・色・記録・CLI。"""

import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.pattern import PatternError, PatternSettings, make_pattern
from retrocore.pattern import catalog, render
from retrocore.pattern.convert import COLOR_PRESETS, pick_from_palette, pixel_density
from retrocore.pattern.motifs import MEANDER_CELLS, MOTIFS, SPIRAL_CELLS, spiral_key
from retrocore.sprite.palette import palette_from_bytes

SIZES = (16, 32, 48)
CASES = [(k, s) for k in MOTIFS for s in SIZES if s >= MOTIFS[k].min_pixel]
COLORS = ((31, 58, 95), (244, 239, 228))


def _tile(key, size, reps=1):
    m = MOTIFS[key]
    return m.pixel(size, 1, pixel_density(key, size, None), reps=reps)


def _components(mask: np.ndarray, eight: bool = False, min_size: int = 1) -> int:
    """タイルを上下・左右につないだ（トーラスの）上での、つながりの数（上下左右。eight で斜めも）。
    min_size より小さいつながりは数えない。"""
    h, w = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    n = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        size = 0
        while stack:
            y, x = stack.pop()
            size += 1
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not eight and dx and dy:
                        continue
                    yy, xx = (y + dy) % h, (x + dx) % w
                    if mask[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        stack.append((yy, xx))
        n += size >= min_size
    return n


# ---- つなぎ目 ----

@pytest.mark.parametrize("key,size", CASES)
def test_pixel_tile_is_seamless(key, size):
    """同じ格子で 2 倍の広さを直接描いた物と、タイルを 2 × 2 に並べた物が、1 ドットも違わない。"""
    tile = _tile(key, size)
    assert tile.shape == (size, size) and tile.dtype == np.uint8
    assert np.array_equal(np.tile(tile, (2, 2)), _tile(key, size, reps=2))


@pytest.mark.parametrize("key", list(MOTIFS))
def test_hires_tile_is_seamless(key):
    """同じ格子で 2 × 2 回分の図形を 1 度に描いた物と、タイルを 2 × 2 に並べた物がほぼ同じ（なめらかにする縁の丸めの違いだけ）。"""
    m = MOTIFS[key]
    line = (m.default_line or 0) * 2.56
    w, h, prims = m.vector(256.0, line, m.default_density)
    one = render.raster_tile(w, h, prims, COLORS, 128).astype(int)
    w2, h2, prims2 = m.vector(256.0, line, m.default_density, reps=2)
    assert (w2, h2) == pytest.approx((w * 2, h * 2))
    two = render.raster_tile(w2, h2, prims2, COLORS, 256).astype(int)
    assert two.shape[:2] == (one.shape[0] * 2, one.shape[1] * 2)
    diff = np.abs(np.tile(one, (2, 2, 1)) - two)
    # 毘沙門亀甲はタイルの縦横の比が無理数で、PNG の高さを整数に丸めたぶん縦に少し伸び縮みし、斜めの線が多いので縁の違いが少し多い
    tol = 0.012 if key == "bishamon" else 0.005
    assert diff.mean() < 0.5 and np.mean(diff.max(axis=2) > 8) < tol


# ---- 小さくして形が残るか ----

@pytest.mark.parametrize("key,size", CASES)
def test_both_colors_used(key, size):
    frac = _tile(key, size).mean()
    lo = 0.03 if key == "bishamon" else 0.1          # 毘沙門亀甲は 1 ドットの線だけ
    assert lo < frac < 0.9


def test_ichimatsu_is_checkerboard():
    for size in SIZES:
        t = _tile("ichimatsu", size)
        h = size // 2
        assert (t[:h, :h] == 0).all() and (t[:h, h:] == 1).all() and (t[h:, :h] == 1).all() and (t[h:, h:] == 0).all()


def test_meander_matches_key_cells():
    for size in SIZES:
        c = size // 8
        assert np.array_equal(_tile("meander", size)[::c, ::c], MEANDER_CELLS)
        assert _components(_tile("meander", size) == 1, eight=True) == 1     # 1 本の線がつながっている


@pytest.mark.parametrize("size", [s for s in SIZES if s >= MOTIFS["asanoha"].min_pixel])
def test_asanoha_lines(size):
    t = _tile("asanoha", size)
    assert _components(t == 1, eight=True) == 1            # 線は全部つながる
    assert (t[:, 0] == 1).all() and (t[:, size // 2] == 1).all()   # 縦の線
    # 線で区切られた地の数: 三角形（横 2 列 × 縦 2 段 × 右向き・左向き）が中心への線で 3 つずつに分かれる。
    # 線が集まる頂点の近くにできる数ドットの隙間は数えない
    assert _components(t == 0, min_size=size // 8) == 2 * 2 * 2 * 3


def test_asanoha_16_is_skipped_with_warning():
    res = make_pattern(PatternSettings("asanoha"), "a")
    assert 16 not in res.pixel_tiles and "_16.png" not in res.files
    assert any("16 px" in w for w in res.warnings)
    assert res.info["warnings"] == res.warnings


@pytest.mark.parametrize("size", SIZES)
def test_seigaiha_rings_visible(size):
    """円の中心の真上の列で、輪の数だけ柄の色の線が見える（線どうしがくっつかない）。"""
    t = _tile("seigaiha", size)
    rings = pixel_density("seigaiha", size, None)
    # 円の中心は x = 0（ドットの境目）。その右のドットの列を、中心（y = size/2）から上へ R の範囲で見る
    col = t[size // 2 - size // 2:size // 2, 0][::-1]
    runs = int(np.sum((col[1:] == 1) & (col[:-1] == 0)) + (col[0] == 1))
    assert runs == rings


@pytest.mark.parametrize("size", SIZES)
def test_shippo_petals(size):
    t = _tile("shippo", size)
    assert _components(t == 1) == 2          # 1 つのタイルに花びらが横向き 1 つ・縦向き 1 つ
    assert _components(t == 0, eight=True) == 1      # 星の形は、先が斜めにとなりの星とつながる


@pytest.mark.parametrize("size", SIZES)
def test_uroko_triangles(size):
    """1 段に三角形が 2 つ（地も 2 つ）。三角形は下へ行くほど広がり、次の段は半分ずれる。"""
    t = _tile("uroko", size)
    c = size // 2
    for y in range(1, c - 1):
        line = t[y]
        assert int(np.sum((line == 1) & (np.roll(line, 1) == 0))) == 2
        assert line.sum() <= t[y + 1].sum()
    assert t[c - 1].all() and not t[0].any()            # 段の下の端で三角形の底辺がつながる
    assert np.array_equal(t[c:], np.roll(t[:c], c // 2, axis=1))
    assert _components(t == 1) == 2                     # 段ごとに 1 つ


@pytest.mark.parametrize("size", [s for s in SIZES if s >= MOTIFS["kikko"].min_pixel])
def test_kikko_hexagons(size):
    """六角形が横 2 つ × 縦 2 段。外の線は全部つながり、内の六角形は離れている。地は六角形ごとに輪と内の 2 つ。"""
    t = _tile("kikko", size)
    assert _components(t == 1, eight=True) == 1 + 4
    assert _components(t == 0) == 4 * 2
    assert (t[:, : size // 8 * 2 + 1] == 1).any(axis=0).all()


def test_kikko_16_is_skipped_with_warning():
    res = make_pattern(PatternSettings("kikko", png_width=64), "k")
    assert 16 not in res.pixel_tiles and any("16 px" in w for w in res.warnings)


@pytest.mark.parametrize("size", SIZES)
def test_star_and_cross(size):
    """星が 2 つ・十字の形の地が 2 つ（上下左右のつながりで）。星は斜めのとなりと角の先で触れる。"""
    t = _tile("star", size)
    assert _components(t == 1) == 2 and _components(t == 0) == 2
    assert _components(t == 1, eight=True) == 1
    assert np.array_equal(t, t.T) and np.array_equal(t, t[::-1, ::-1])      # 星も十字も対称


@pytest.mark.parametrize("size", SIZES)
def test_celtic_over_under(size):
    """帯をたどると上・下が交互になる: 右下がりの帯（対角線）は (0, 0) の交わりで上・(q, q) で下（両側に地の切れ目）。
    右上がりの帯はその逆。"""
    t = _tile("celtic", size)
    q = size // 2
    diag = t[np.arange(size), np.arange(size)]
    anti = t[np.arange(size), size - 1 - np.arange(size)]

    def gaps(line):
        return [int(i) for i in np.nonzero((line == 0) & (np.roll(line, 1) == 1))[0]]

    g = gaps(diag)
    assert len(g) == 2 and all(abs(i - q) < q // 2 for i in g)                 # (q, q) の近く
    assert diag[q - 1:q + 1].all() and diag[:2].all() and diag[-2:].all()       # 交わりの真ん中は帯の色
    g = gaps(anti)
    assert len(g) == 2 and all(min(i, size - i) < q // 2 for i in g)           # タイルの角の近く
    assert 0.4 < t.mean() < 0.8


@pytest.mark.parametrize("size", SIZES)
def test_kagome_lines(size):
    """横の線は P/2 + kP の行。線は全部つながり、地は六角形 4 つと三角形 8 つ。"""
    t = _tile("kagome", size)
    P = size // 2
    assert t[P // 2].all() and t[P // 2 + P].all()
    assert _components(t == 1, eight=True) == 1
    assert _components(t == 0) == 4 + 8


@pytest.mark.parametrize("size", SIZES)
def test_tatewaku_bands(size):
    """帯が 2 本で、どの行でもつながっている（すぼまった所でも途切れない）。となりの帯とふくらむ所が逆。"""
    t = _tile("tatewaku", size)
    S = size // 2
    assert _components(t == 1) == 2
    for y in range(size):
        assert int(np.sum((t[y] == 1) & (np.roll(t[y], 1) == 0))) == 2
    assert t[0, :S].sum() > t[0, S:].sum() and t[S, :S].sum() < t[S, S:].sum()


@pytest.mark.parametrize("size", SIZES)
def test_yagasuri_columns(size):
    """列の中は左右対称の山の形で、S ごとにくり返す。となりの列は S/2 ずれる。"""
    t = _tile("yagasuri", size)
    S = size // 2
    left, right = t[:, :S], t[:, S:]
    assert np.array_equal(left, left[:, ::-1]) and np.array_equal(left[:S], left[S:])
    assert np.array_equal(right, np.roll(left, S // 2, axis=0))
    assert t.mean() == 0.5


@pytest.mark.parametrize("size", SIZES)
def test_ajiro_weave(size):
    """市松のマスの中で、板が横と縦に交互。板の行（列）の中は同じ色。"""
    t = _tile("ajiro", size)
    C = size // 2
    a, b = t[:C, :C], t[:C, C:]
    assert (a == a[:, :1]).all() and (b == b[:1, :]).all()
    assert np.array_equal(a, b.T) and a.any() and not a.all()
    assert t.mean() == 0.75


@pytest.mark.parametrize("size", SIZES)
def test_higaki_weave(size):
    """網代を 45° 回した形: 板は 45° の向きに続き、板と隙間は同じ太さ。"""
    t = _tile("higaki", size)
    assert t.mean() == 0.5
    # 斜めに 1 つ進んでも同じ色の所が大半（板が 45° の向き。違うのはマスの角だけ）
    same = np.mean((t == np.roll(np.roll(t, 1, 0), 1, 1)) | (t == np.roll(np.roll(t, 1, 0), -1, 1)))
    assert same > 0.95


@pytest.mark.parametrize("size", [s for s in SIZES if s >= MOTIFS["hishi"].min_pixel])
def test_hishi_diamonds(size):
    """ひし形の格子の線が全部つながり、中の塗ったひし形 4 つは離れている。線で区切られた地は 4 つ。"""
    t = _tile("hishi", size)
    assert _components(t == 1, eight=True) == 1 + 4
    assert _components(t == 0) == 4


@pytest.mark.parametrize("size", SIZES)
def test_wachigai_rings(size):
    """輪はとなりと重なって全部つながる。上下・左右・斜めに対称。"""
    t = _tile("wachigai", size)
    assert _components(t == 1) == 1
    assert np.array_equal(t, t.T) and np.array_equal(t, t[::-1]) and np.array_equal(t, t[:, ::-1])


@pytest.mark.parametrize("size", SIZES)
def test_komochi_lines(size):
    """太い線（2u）・隙間（u）・細い線（u）が縦と横に。"""
    t = _tile("komochi", size)
    u = size // 16
    assert t[:2 * u].all() and t[3 * u:4 * u].all()
    assert not t[2 * u:3 * u, 4 * u:].any() and not t[4 * u:, 4 * u:].any()
    assert np.array_equal(t, t.T)


@pytest.mark.parametrize("size", SIZES)
def test_amime_net(size):
    """網の線は全部つながり、目（地）は 8 つ。"""
    t = _tile("amime", size)
    assert _components(t == 1) == 1
    assert _components(t == 0) == 8


def test_spiral_meander():
    """8 × 8 で同じ作り方をすると今のメアンダー。16 × 16 は 1 本の線で、どのマスもとなりの線と 1 マス空く。"""
    assert np.array_equal(spiral_key(8), MEANDER_CELLS)
    for size in SIZES:
        t = _tile("spiral", size)
        c = size // 16
        assert np.array_equal(t[::c, ::c], SPIRAL_CELLS)
        assert _components(t == 1, eight=True) == 1 and _components(t == 0) == 1
    cells = np.tile(SPIRAL_CELLS, (3, 3))
    # 2 × 2 のマスがすべて線になる所が無い（線どうしがくっついていない）
    assert not (cells[:-1, :-1] & cells[1:, :-1] & cells[:-1, 1:] & cells[1:, 1:]).any()


@pytest.mark.parametrize("size", SIZES)
def test_hexagram_stars(size):
    """星が 4 つ（2 段 × 2 つ）で、互いに離れている。上下・左右に対称。"""
    t = _tile("hexagram", size)
    assert _components(t == 1, eight=True) == 4 and _components(t == 0) == 1
    assert np.array_equal(t, t[:, ::-1]) and np.array_equal(t, t[::-1])


@pytest.mark.parametrize("size", SIZES)
def test_mimasu_nested_squares(size):
    """マスごとに、枡の 2 つの輪と真ん中の四角（つながりは 3 つ）。地はマスのあいだの格子と、輪のあいだ 2 つ。上下・左右・斜めに対称。"""
    t = _tile("mimasu", size)
    assert _components(t == 1) == 3 and _components(t == 0) == 3
    assert np.array_equal(t, t.T) and np.array_equal(t, t[::-1]) and np.array_equal(t, t[:, ::-1])
    u = size // 16
    assert not t[:u].any() and t[u:3 * u, u:-u].all()                 # となりのマスとのあいだ・外の枡の上の辺


@pytest.mark.parametrize("size", SIZES)
def test_sankuzushi_rods(size):
    """1 つのタイルに 4 つのマス × 棒 3 本。棒は離れていて、横の棒のマスと縦の棒のマスが市松に並ぶ。"""
    t = _tile("sankuzushi", size)
    C = size // 2
    assert _components(t == 1) == 12 and _components(t == 0) == 1
    a, b = t[:C, :C], t[:C, C:]
    assert np.array_equal(a, b.T) and np.array_equal(t[C:, C:], a)
    assert (a[:, C // 8:-C // 8] == a[:, C // 8:C // 8 + 1]).all()     # 横の棒（行の中は同じ色）


@pytest.mark.parametrize("size", SIZES)
def test_matsukawabishi_shapes(size):
    """形は 2 つ（格子の所と真ん中）で離れている。左右・上下に対称で、真ん中の形はずらした同じ形。"""
    t = _tile("matsukawabishi", size)
    assert _components(t == 1, eight=True) == 2 and _components(t == 0) == 1
    assert np.array_equal(t, t[:, ::-1]) and np.array_equal(t, t[::-1])
    assert np.array_equal(t, np.roll(np.roll(t, size // 2, 0), size // 2, 1))
    # 段の付いた形: 真ん中の行がいちばん広く、小さなひし形の所で幅が一度狭くなってから、また広がる
    h = size // 2
    widths = t[h - h // 2 - 1:h + 1, h - h // 2:h + h // 2].sum(axis=1)[::-1]
    assert widths[0] == widths.max() and any(widths[i] < widths[i + 1] for i in range(len(widths) - 1))


@pytest.mark.parametrize("size", SIZES)
def test_fundo_weights(size):
    """横向きの分銅（柄）と縦向きの分銅（地）が 2 つずつ、互い違い。柄と地は 90° 回すと入れ替わる。"""
    t = _tile("fundo", size)
    assert _components(t == 1) == 2 and _components(t == 0) == 2
    assert t.mean() == 0.5
    assert np.array_equal(np.rot90(t), 1 - t)
    d = size // 2
    row, col = t[d // 2], t[:, d // 2]                          # 柄の分銅の真ん中を通る横と縦
    assert row[:d].sum() < col[:d].sum()                         # 左右がへこみ、上下はふくらむ


@pytest.mark.parametrize("key,count", [("gyogi", 8), ("kanoko", 8), ("kakudoshi", 16)])
@pytest.mark.parametrize("size", SIZES)
def test_komon_dots(key, size, count):
    """江戸小紋の点（既定の密度 2）: 1 つのタイルに決まった数の点が離れて並ぶ（斜めにもくっつかない）。点は対称。"""
    t = _tile(key, size)
    assert _components(t == 1, eight=True) == count
    assert np.array_equal(t, t.T)
    if key != "kanoko":                     # 鹿の子は粒を半ドットずらすので、上下の反転は 1 ドットずれる
        assert np.array_equal(t, t[::-1])
    else:
        assert np.array_equal(np.roll(t[::-1], 1, axis=0), t)


@pytest.mark.parametrize("size", SIZES)
def test_kanoko_holes(size):
    """鹿の子の粒は、真ん中に地の穴が空いている（地のつながりは、外の地 1 つと穴 8 つ）。"""
    t = _tile("kanoko", size)
    assert _components(t == 0) == 1 + 8
    assert t[0, 0] == 0 and t[0, :size // 8 + 1].any()                # 粒の真ん中（(0, 0) のドット）が穴で、そのまわりが粒


@pytest.mark.parametrize("size", [s for s in SIZES if s >= MOTIFS["octagon"].min_pixel])
def test_octagon_tiles(size):
    """八角形 4 つと小さな正方形 4 つが離れて並び、あいだの地は全部つながる。"""
    t = _tile("octagon", size)
    assert _components(t == 1, eight=True) == 8 and _components(t == 0) == 1
    assert np.array_equal(t, t.T) and np.array_equal(t, t[::-1]) and np.array_equal(t, t[:, ::-1])


@pytest.mark.parametrize("size", SIZES)
def test_herringbone_twill(size):
    """4 本ごとに斜めの筋の向きが逆になり、折り返す所で筋がずれる（同じ並びの列がとなり合わない）。"""
    t = _tile("herringbone", size)
    c = size // 8
    cells = t[::c, ::c]
    assert cells.mean() == 0.5
    assert np.array_equal(cells[:, 1], np.roll(cells[:, 0], -1)) and np.array_equal(cells[:, 5], np.roll(cells[:, 4], 1))
    assert not np.array_equal(cells[:, 3], cells[:, 4]) and not np.array_equal(cells[:, 7], cells[:, 0])


@pytest.mark.parametrize("size", [s for s in SIZES if s >= MOTIFS["argyle"].min_pixel])
def test_argyle_lines(size):
    """ひし形の市松に、色を入れ替えた細い線。線を除くと、ひし形の境が 2:1 の傾きで並ぶ市松になる。"""
    t = _tile("argyle", size)
    P = size // 2
    x, y = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
    fill = ((np.floor((x - y / 2) / P) + np.floor((x + y / 2) / P)) % 2 == 0)
    lines = t != fill
    assert 0.05 < lines.mean() < 0.2                             # 線は細い
    assert lines.sum(axis=1).min() >= 2                          # どの行にも 2 本の線が通る
    assert t.mean() == 0.5


@pytest.mark.parametrize("key", ["argyle", "octagon", "tasuki", "bishamon", "same", "celtic_key", "hanabishi",
                                 "irekobishi", "yukiwa", "arare", "glen"])
def test_new_16_is_skipped_with_warning(key):
    res = make_pattern(PatternSettings(key, png_width=64), "a")
    assert 16 not in res.pixel_tiles and any("16 px" in w for w in res.warnings)


@pytest.mark.parametrize("size", [48, 96])
def test_bishamon_trios(size):
    """線は全部つながり、線で区切られた地（Ｙの字の形）は 1 つのタイルに 4 つ（六角形 12 個を 3 つずつ）。"""
    t = _tile("bishamon", size)
    assert _components(t == 1, eight=True) == 1 and _components(t == 0) == 4


def test_bishamon_small_sizes_skipped():
    res = make_pattern(PatternSettings("bishamon", png_width=64), "b")
    assert sorted(res.pixel_tiles) == [48]
    assert sum("px のドット絵" in w for w in res.warnings) == 2           # 16・32 px は割り切れなくても止めずに警告


@pytest.mark.parametrize("size", [32, 48])
def test_tasuki_double_lines(size):
    """2 本ずつの斜めの線が全部つながり、線に囲まれた地は大きなひし形 8 つと、2 本の線のあいだの小さな地。"""
    t = _tile("tasuki", size)
    assert _components(t == 1) == 1 and _components(t == 0) == 32
    big = [n for n in [_components(t == 0, min_size=size * size // 32)]]
    assert big == [8]


@pytest.mark.parametrize("size", SIZES)
def test_stripes(size):
    """滝縞は 4 本の縞が細くなっていく・よろけ縞は 2 本の縞が行ごとに横にずれる・山道は 4 本の山の形の縞。"""
    t = _tile("takijima", size)
    widths = [int(w) for w in np.diff(np.flatnonzero(np.diff(np.r_[0, t[0], 0])))[::2]]
    assert widths == [4 * size // 16, 3 * size // 16, 2 * size // 16, size // 16] and (t == t[:1]).all()
    t = _tile("yoroke", size)
    assert _components(t == 1) == 2 and t.mean() == 0.5
    assert not (t == t[:1]).all()                                        # 揺れている
    t = _tile("yamamichi", size)
    assert _components(t == 1) == 4 and _components(t == 0) == 4 and np.array_equal(t, t[:, ::-1])


@pytest.mark.parametrize("size", [48, 96])
def test_same_dots(size):
    """点は 48 個が離れて並び（欠けた点を作らない: どの点も同じ大きさ）、地は全部つながる。"""
    t = _tile("same", size)
    assert _components(t == 1, eight=True) == 48 and _components(t == 0) == 1
    assert np.array_equal(t, t[:, ::-1])


@pytest.mark.parametrize("size", SIZES)
def test_kasuri(size):
    """井桁は 4 つで、真ん中に地の四角が残る。十字絣は 4 つ。どちらも 1 段おきに半分ずれる。"""
    t = _tile("igeta", size)
    C = size // 2
    assert _components(t == 1) == 4 and _components(t == 0) == 1 + 4
    assert np.array_equal(t[C:], np.roll(t[:C], C // 2, axis=1))
    t = _tile("juji", size)
    assert _components(t == 1) == 4 and _components(t == 0) == 1
    assert np.array_equal(t[C:], np.roll(t[:C], C // 2, axis=1))


@pytest.mark.parametrize("size", SIZES)
def test_gingham_plain_weave(size):
    """同じ色の糸が交わる所は無地、違う色が交わる所は 1 本ずつの市松。"""
    t = _tile("gingham", size)
    c = size // 16
    cells = t[::c, ::c]
    assert cells[:8, :8].all() and not cells[8:, 8:].any()
    mixed = cells[:8, 8:]
    assert np.array_equal(mixed, (np.add.outer(np.arange(8), np.arange(8, 16)) % 2 == 1).astype(np.uint8))


@pytest.mark.parametrize("size", SIZES)
def test_diamond_twill(size):
    t = _tile("diamond_twill", size)
    assert t.mean() == 0.5 and _components(t == 1) == 2 and _components(t == 0) == 2
    assert np.array_equal(t, t.T) and np.array_equal(t, t[::-1]) and np.array_equal(t, t[:, ::-1])


@pytest.mark.parametrize("size", [32, 48])
def test_celtic_key(size):
    """メアンダーの鍵を 45° 回した形: 線も地も 1 つにつながり、u・v の格子のマスが鍵のマスと同じ。"""
    t = _tile("celtic_key", size)
    assert _components(t == 1) == 1 and _components(t == 0) == 1 and t.mean() == 0.5
    c = size // 8
    for a in range(8):
        for b in range(8):
            u, v = a * c + c // 2, b * c + c // 2            # マスの真ん中（u + v が奇数になる所）
            if (u + v) % 2 == 0:
                v += 1
            x, y = (u + v + 1) // 2 - 1, (v - u + 1) // 2 - 1
            assert t[y % size, x % size] == MEANDER_CELLS[b, a]


@pytest.mark.parametrize("size", [32, 48])
def test_diag_lattice_motifs(size):
    """花菱は花 2 つ（花びらは斜めにつながる）・入子菱はひし形 2 つ × 3 重・雪輪は 2 つ。どれも上下・左右に対称。"""
    t = _tile("hanabishi", size)
    assert _components(t == 1, eight=True) == 2 and _components(t == 1) == 8 and _components(t == 0, eight=True) == 1
    t2 = _tile("irekobishi", size)
    assert _components(t2 == 1) == 6 and _components(t2 == 0) == 1 + 2 * 2
    t3 = _tile("yukiwa", size)
    assert _components(t3 == 1) == 2 and _components(t3 == 0) == 1
    for a in (t, t2, t3):
        assert np.array_equal(a, a[::-1]) and np.array_equal(a, a[:, ::-1])
    # 雪輪は縁にくぼみがある（円より小さい）
    p = size / 2
    assert t3.sum() < 2 * np.pi * (0.5 * p) ** 2


@pytest.mark.parametrize("size", [32, 48])
def test_arare_dots(size):
    t = _tile("arare", size)
    assert _components(t == 1, eight=True) == 8 and _components(t == 0) == 1


@pytest.mark.parametrize("size", SIZES)
def test_okina_and_windowpane(size):
    """翁格子は太い線 2u と細い線 u が 2 本（あいだは 4u）。ウィンドウペンは u の線だけ。"""
    u = size // 16
    t = _tile("okina", size)
    assert t[:, :2 * u].all() and t[:, 6 * u:7 * u].all() and t[:, 11 * u:12 * u].all()
    assert _components(t == 0) == 9 and np.array_equal(t, t.T)
    t = _tile("windowpane", size)
    assert t[:, :u].all() and t[:u].all() and t.sum() == size * size - (size - u) ** 2


def test_glen_check():
    """48 px で糸 1 本 1 ドット: 左上（4 本ずつ同士）は千鳥格子、右下（2 本ずつ同士）は細かい千鳥。"""
    t = _tile("glen", 48)
    assert t.mean() == 0.5
    assert np.array_equal(t[:8, :8], _tile("chidori", 16)[::2, ::2])


CHIDORI_KEY = ("####..##", "#####..#", "######..", "####.##.", "##......", ".##.....", "..##....", "#..#....")


@pytest.mark.parametrize("size", SIZES)
def test_chidori_houndstooth(size):
    t = _tile("chidori", size)
    c = size // 8
    assert ["".join("#" if v else "." for v in row) for row in t[::c, ::c]] == list(CHIDORI_KEY)
    assert t.mean() == 0.5 and _components(t == 1) == 1 and _components(t == 0) == 1


@pytest.mark.parametrize("key", ["ichimatsu", "meander", "shippo", "star", "celtic", "tatewaku", "yagasuri", "ajiro",
                                 "higaki", "komochi", "chidori", "amime", "wachigai", "spiral", "mimasu", "sankuzushi",
                                 "matsukawabishi", "fundo", "gyogi", "kakudoshi", "octagon", "herringbone",
                                 "tasuki", "takijima", "yoroke", "yamamichi", "same", "igeta", "juji", "gingham",
                                 "diamond_twill", "celtic_key", "hanabishi", "irekobishi", "yukiwa", "arare", "okina",
                                 "windowpane", "glen"])
def test_pixel_and_vector_agree(key):
    """塗り分けの文様は、ドット絵と高解像度の絵がほぼ同じ形（同じ元から描いている）。"""
    m = MOTIFS[key]
    w, h, prims = m.vector(48.0, 0, m.default_density)
    img = render.raster_tile(w, h, prims, COLORS, 48 * 8)
    lum = img.mean(axis=2)[4::8, 4::8]      # ドットの中心
    pix = _tile(key, 48)
    agree = np.mean((lum > 140) == (pix == 1))
    assert agree > 0.95


# ---- 出力 ----

def test_make_pattern_outputs(tmp_path):
    res = make_pattern(PatternSettings("seigaiha"), "s")
    assert set(res.files) == {".svg", "_sheet.svg", ".png", "_16.png", "_32.png", "_48.png", "_sample.png", ".json",
                              "_description.md"}
    for k in (".svg", "_sheet.svg"):
        root = ET.fromstring(res.files[k].decode("utf-8"))
        assert root.tag.endswith("svg")
    root = ET.fromstring(res.files[".svg"].decode("utf-8"))
    assert root.get("viewBox") == "0 0 512 512"
    for size in SIZES:
        p = tmp_path / f"{size}.png"
        p.write_bytes(res.files[f"_{size}.png"])
        img = Image.open(p)
        assert img.mode == "P" and img.size == (size, size)
        assert np.array_equal(np.asarray(img), res.pixel_tiles[size])
        assert img.getpalette()[:6] == [31, 58, 95, 244, 239, 228]
    info = json.loads(res.files[".json"])
    assert info["name"] == "青海波" and info["colors"] == {"ground": "#1f3a5f", "figure": "#f4efe4"}
    assert info["settings"]["preset"] == "ai" and info["settings"]["pixel_density"] == {"16": 2, "32": 3, "48": 4}
    assert "s.svg" in info["files"]
    desc = res.files["_description.md"].decode("utf-8")
    assert "Seigaiha" in desc and "（要確認）" in desc


def test_same_settings_same_bytes():
    a = make_pattern(PatternSettings("asanoha", preset="shu"), "x").files
    b = make_pattern(PatternSettings("asanoha", preset="shu"), "x").files
    assert a == b


def test_asanoha_vector_is_equilateral():
    w, h, prims = MOTIFS["asanoha"].vector(512.0, 5.0, 1)
    assert h == pytest.approx(w / np.sqrt(3))
    tile = render.visible(prims, w, h)
    assert tile and len(tile) < len(prims)


# ---- 色 ----

def test_colors_direct_and_preset():
    res = make_pattern(PatternSettings("ichimatsu", colors=("#000000", "#ffffff"), pixel_sizes=(16,)), "c")
    assert res.colors == ((0, 0, 0), (255, 255, 255))
    assert "preset" not in res.info["settings"]
    for key in COLOR_PRESETS:
        make_pattern(PatternSettings("ichimatsu", preset=key, pixel_sizes=(16,), png_width=64), "c")


def test_palette_from_still_file():
    gpl = b"GIMP Palette\nName: room\n#\n 20  20  30 a\n200 180 120 b\n 90  60  40 c\n250 250 240 d\n"
    pal = palette_from_bytes(gpl, "room.gpl")
    assert pick_from_palette(pal, None) == ((20, 20, 30), (250, 250, 240))      # いちばん暗い色と明るい色
    assert pick_from_palette(pal, (2, 1)) == ((90, 60, 40), (200, 180, 120))
    res = make_pattern(PatternSettings("meander", palette=pal, pick=(2, 1), palette_name="room.gpl",
                                       pixel_sizes=(16,), png_width=64), "m")
    assert res.info["settings"]["palette"] == "room.gpl" and res.info["settings"]["pick"] == [2, 1]
    with pytest.raises(PatternError):
        pick_from_palette(pal, (0, 9))
    with pytest.raises(PatternError):
        pick_from_palette(pal, (1, 1))


@pytest.mark.parametrize("kw", [dict(motif="nami"), dict(motif="ichimatsu", colors=("#123", "#ffffff")),
                                dict(motif="meander", pixel_sizes=(20,)), dict(motif="ichimatsu", preset="neon"),
                                dict(motif="seigaiha", density=12, pixel_sizes=(16,)),
                                dict(motif="ichimatsu", colors=("#ffffff", "#ffffff"))])
def test_bad_settings(kw):
    with pytest.raises(PatternError):
        make_pattern(PatternSettings(**kw), "x")


# ---- 記録 ----

def test_catalog_has_every_motif():
    cat = catalog.load_catalog()
    assert set(cat) == set(MOTIFS)
    for key, m in cat.items():
        for field in ("name", "reading", "name_en", "region", "meaning", "meaning_en", "sources", "design_note"):
            assert m[field], (key, field)
        assert m["sources"] and all({"title", "rights", "checked"} <= set(s) for s in m["sources"])
        assert m["region"] in ("日本", "古代ギリシャ", "古代ケルト", "ケルト（中世初期）", "イスラム幾何学",
                               "ヨーロッパの織物", "ヨーロッパの編み物（スコットランド）")   # 権利の問題が少ない地域だけ


# ---- CLI ----

def test_cli_one_and_all(tmp_path, capsys):
    assert cli_main(["shippo", "--out", str(tmp_path / "七宝"), "--pixel-sizes", "16,32", "--png-width", "128"]) == 0
    assert (tmp_path / "七宝.svg").exists() and (tmp_path / "七宝_32.png").exists()
    assert not (tmp_path / "七宝_48.png").exists()
    assert cli_main(["all", "--out", str(tmp_path / "all"), "--png-width", "64", "--preset", "kin"]) == 0
    for key in MOTIFS:
        assert (tmp_path / "all" / f"{key}.json").exists()
    assert "16 px" in capsys.readouterr().err       # 麻の葉の 16 px は作らない警告
    assert cli_main(["list"]) == 0


def test_cli_palette(tmp_path):
    hexfile = tmp_path / "p.hex"
    hexfile.write_text("101010\nf0e0d0\n804020\n")
    assert cli_main(["ichimatsu", "--out", str(tmp_path / "i"), "--palette", str(hexfile), "--pick", "2,1",
                     "--pixel-sizes", "16", "--png-width", "64"]) == 0
    info = json.loads((tmp_path / "i.json").read_text(encoding="utf-8"))
    assert info["colors"] == {"ground": "#804020", "figure": "#f0e0d0"}


@pytest.mark.parametrize("argv", [["nami"], ["ichimatsu", "--pick", "0,1"], ["ichimatsu", "--colors", "#000000"],
                                  ["meander", "--pixel-sizes", "12"]])
def test_cli_errors(tmp_path, argv):
    assert cli_main(argv + ["--out", str(tmp_path / "x")]) == 2


# ---- 32 ビット（Pyodide。ブラウザ版を作るとき用） ----

@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_runs_with_int32_numpy():
    expected = {k: make_pattern(PatternSettings(k, png_width=64), k).files for k in MOTIFS}
    with emulate_int32():
        got = {k: make_pattern(PatternSettings(k, png_width=64), k).files for k in MOTIFS}
    assert got == expected
