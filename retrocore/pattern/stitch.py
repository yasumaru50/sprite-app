"""クロスステッチの図案のもとになるマス目の絵（1 画素 ＝ 1 目）を作る。

今のドット絵のタイル（`motifs.py` の `pixel()`。1 ドット ＝ 1 目）を並べて、幅 × 高さの目の数の絵にし、

1. 形で切る: 円（既定。幅と高さが違うときは楕円）か四角。中心は図の中心。外は「刺さない所」（透明）
2. 縁: 形の外側に N 目（既定 2。0 で無し）の縁を足す。縁の色は柄とは別に決められる
3. 地: 既定で刺さない（布の色のまま）。PNG では透明、見るための PNG では布の色で塗る
4. 色: 地・柄の 2 色（今の色の決め方）か、DMC の糸の番号（`floss.json`。目安の色は自分で決めた値で、公式の値ではない）
5. 数える: 色ごとの目の数・全部の目の数・孤立した目（上下左右ななめの 8 目に同じ色が無い目）
6. 大きさの表: 14・16・18 カウントのときの仕上がりの大きさ（cm と inch）

出すファイル（`<出力名>` の後ろ）: `_stitch.png`（1 画素 ＝ 1 目。刺さない所は透明のインデックスカラー）・
`_stitch_preview.png`（1 目を 8 画素に拡大し、布の色で地を塗り、10 目ごとに薄い線）・`_stitch.json`（目の数・色・孤立した目・大きさの表）。
`pdf` を付けると `_stitch.pdf`（印刷用の図案。英語。`pdf.py`）も出す（付けないときは前とバイト単位で同じ）。
`stitched` を付けると、刺したように見える見本画像 `_stitched_hoop.png`・`_stitched_plain.png`（`stitched.py`）も出す（付けないときは前とバイト単位で同じ）。

32 ビット（Pyodide）でも動くように、`np.bincount`・`np.repeat` などは使わない（数えるのは `np.count_nonzero`、拡大は番号の配列で引く）。
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .convert import PatternError, hex_color, parse_color, pixel_density
from .motifs import BG, FG, MOTIFS, MotifError

SHAPES = {"circle": "円", "square": "四角"}
DEFAULT_SHAPE = "circle"
DEFAULT_BORDER = 2
MAX_STITCH = 400            # 幅・高さの目の数の上限（Pyodide でも数秒で終わる大きさ）
MAX_BORDER = 20
PREVIEW_SCALE = 8           # 見るための PNG の 1 目の画素
GRID_EVERY = 10             # 見るための PNG の薄い線（何目ごとか）
COUNTS = (14, 16, 18)       # 大きさの表のカウント（1 インチの目の数）
TILE_RANGE = (16, 64)       # タイルの大きさを自分で選ぶときの範囲
SCREEN_NOTE = "画面の色は目安です。糸の色は DMC の色見本で確かめてください（目安の色は公式の値ではありません）。"

FLOSS_PATH = Path(__file__).with_name("floss.json")


@lru_cache(maxsize=1)
def _floss_table() -> dict:
    return json.loads(FLOSS_PATH.read_text(encoding="utf-8"))


def load_floss() -> dict:
    """糸の番号（小文字）→ {"name", "name_ja", "hex"}。"""
    return _floss_table()["floss"]


def floss_entry(code: str) -> tuple[str, dict]:
    key = code.strip().lower()
    table = load_floss()
    if key not in table:
        raise PatternError(f"糸の番号 {code.strip()} は表にありません（{', '.join(table)} から選ぶ。表は retrocore/pattern/floss.json）")
    return key, table[key]


@dataclass
class StitchSettings:
    width: int
    height: int
    tile: int | None = None               # タイルの大きさ（目）。None は自分で選ぶ
    shape: str = DEFAULT_SHAPE
    border: int = DEFAULT_BORDER
    stitch_ground: bool = False           # 地も刺す（既定は刺さない ＝ 布の色）
    floss: tuple[str | None, ...] | None = None   # 糸の番号（柄, 縁, 地）。空は None
    border_color: str | None = None       # 糸の番号を使わないときの縁の色（#rrggbb）。None は柄と同じ
    fabric: str | None = None             # 布の色（#rrggbb）。None は地の色
    pdf: bool = False                     # 図案の PDF（_stitch.pdf）も作る
    pdf_paper: str = "a4"                 # PDF の紙の大きさ（a4・letter）
    stitched: tuple[str, ...] = ()        # 刺したように見える見本画像の形（hoop・plain）。空は作らない
    stitched_size: int = 2000             # 見本画像の一辺の画素
    stitch_set: str | None = None         # 配色の組（stitch_sets.json）。組の全部の配色の PDF と表紙も作る
    pdf_shop: str | None = None           # PDF の利用の決まりに入れる売る人（ショップ）の名前。None は仮の英文
    pdf_finished: str = "sell-small"      # 刺した完成品の扱い（sell-small: 少量なら売ってよい・personal: 個人で楽しむだけ）
    pdf_contact: str | None = None        # 問い合わせ先の 1 行（英語）。None は「買った店から連絡を」
    beads: tuple[str, ...] = ()           # ビーズ織りの図案の編み方（loom・brick・peyote。beads.py）。空は作らない

    def seller(self) -> dict | None:
        """PDF の利用の決まりに入れる売る人（pdf.seller_terms() の形）。名前が無ければ None（仮の英文）。"""
        if not self.pdf_shop:
            return None
        return {"shop": self.pdf_shop, "finished": self.pdf_finished, "contact": self.pdf_contact}

    def validate(self):
        for v, what in ((self.width, "幅"), (self.height, "高さ")):
            if not 1 <= v <= MAX_STITCH:
                raise PatternError(f"マス目の{what}は 1〜{MAX_STITCH} 目にしてください（今は {v}）")
        if self.shape not in SHAPES:
            raise PatternError(f"知らない形です: {self.shape}（{', '.join(SHAPES)} から選ぶ）")
        if not 0 <= self.border <= MAX_BORDER:
            raise PatternError(f"縁は 0〜{MAX_BORDER} 目にしてください（今は {self.border}）")
        if self.tile is not None and not 1 <= self.tile <= MAX_STITCH:
            raise PatternError(f"タイルの大きさは 1〜{MAX_STITCH} 目にしてください（今は {self.tile}）")
        if self.floss is not None:
            for c in self.floss:
                if c:
                    floss_entry(c)
            if not self.floss or not self.floss[0]:
                raise PatternError("糸の番号は 柄,縁,地 の順に書き、柄の番号は省けません")
            if len(self.floss) > 3:
                raise PatternError("糸の番号は 柄,縁,地 の 3 つまでです")
            if len(self.floss) == 3 and self.floss[2] and not self.stitch_ground:
                raise PatternError("地の糸の番号は、地も刺すときだけ書けます")
            if self.border_color is not None:
                raise PatternError("縁の色は、糸の番号を使うときは 柄,縁 の 2 つ目の番号で書いてください")
        if self.border_color is not None:
            parse_color(self.border_color)
        if self.fabric is not None:
            parse_color(self.fabric)
        from .pdf import PAPERS
        if self.pdf_paper not in PAPERS:
            raise PatternError(f"知らない紙の大きさです: {self.pdf_paper}（{', '.join(PAPERS)} から選ぶ）")
        from .pdf import FINISHED_CHOICES
        if self.pdf_finished not in FINISHED_CHOICES:
            raise PatternError(f"知らない完成品の扱いです: {self.pdf_finished}（{', '.join(FINISHED_CHOICES)} から選ぶ）")
        for v, what, most in ((self.pdf_shop, "ショップの名前", 40), (self.pdf_contact, "問い合わせ先", 120)):
            if v is not None and (not v.strip() or len(v) > most or any(not 32 <= ord(ch) < 127 for ch in v)):
                raise PatternError(f"{what}は英数字と記号（ASCII）で 1〜{most} 文字にしてください（PDF は英語のフォントで書くため）")
        from .stitched import FRAMES, validate_size
        for f in self.stitched:
            if f not in FRAMES:
                raise PatternError(f"知らない見本画像の形です: {f}（{', '.join(FRAMES)} から選ぶ）")
        if self.stitched:
            validate_size(self.stitched_size)
        if self.stitch_set is not None:
            from .stitch_set import set_entry
            set_entry(self.stitch_set)
            used = [n for n, v in (("--floss", self.floss), ("--fabric", self.fabric), ("--border-color", self.border_color))
                    if v is not None]
            if self.stitch_ground:
                used.append("--stitch-ground")
            if used:
                raise PatternError(f"配色の組（--stitch-set）は布と糸の色を組から決めるので、{'・'.join(used)} とは一緒に使えません")
        from .beads import KINDS as BEAD_KINDS
        for k in self.beads:
            if k not in BEAD_KINDS:
                raise PatternError(f"知らないビーズの編み方です: {k}（{', '.join(BEAD_KINDS)} から選ぶ）")


def parse_size(text) -> tuple[int, int]:
    """「64」か「64x48」（幅 × 高さ）。"""
    t = str(text).strip().lower().replace("×", "x")
    parts = t.split("x") if "x" in t else [t, t]
    try:
        w, h = (int(p.strip()) for p in parts)
    except ValueError:
        raise PatternError(f"マス目の目の数は 64 か 64x48 の形で書いてください（{text!r}）") from None
    return w, h


def parse_floss(text) -> tuple[str | None, ...] | None:
    """「柄,縁,地」の糸の番号（空の所は None）。空の文字は None。"""
    if text is None:
        return None
    parts = [p.strip() for p in str(text).split(",")]
    if not any(parts):
        return None
    return tuple(p or None for p in parts)


def stitch_from_values(stitch, tile=None, shape=None, border=None, border_color=None, stitch_ground=False,
                       floss=None, fabric=None, pdf=False, pdf_paper=None, stitched=None,
                       stitched_size=None, stitch_set=None, pdf_shop=None, pdf_finished=None,
                       pdf_contact=None, beads=None) -> StitchSettings | None:
    """CLI と画面に共通の組み立て（文字か数から）。stitch が空なら None（ほかの設定が書いてあればエラー）。"""
    if stitch is None or str(stitch).strip() == "":
        used = [n for n, v in (("--stitch-tile", tile), ("--shape", shape), ("--border", border),
                               ("--border-color", border_color), ("--floss", floss), ("--fabric", fabric),
                               ("--pdf-paper", pdf_paper), ("--stitched", stitched),
                               ("--stitched-size", stitched_size), ("--stitch-set", stitch_set),
                               ("--pdf-shop", pdf_shop), ("--pdf-finished", pdf_finished), ("--pdf-contact", pdf_contact),
                               ("--beads", beads))
                if v not in (None, "")]
        if stitch_ground:
            used.append("--stitch-ground")
        if pdf:
            used.append("--pdf")
        if used:
            raise PatternError(f"{'・'.join(used)} は --stitch（マス目の目の数）と一緒に使います")
        return None
    w, h = parse_size(stitch)

    def _int(v, what):
        if v in (None, ""):
            return None
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise PatternError(f"{what}は整数で書いてください（{v!r}）") from None
        if f != int(f):
            raise PatternError(f"{what}は整数で書いてください（{v!r}）")
        return int(f)

    b = _int(border, "縁の目の数")
    from .stitched import DEFAULT_SIZE as STITCHED_SIZE, parse_choice
    frames = parse_choice(stitched) if stitched not in (None, "") else ()
    from .beads import parse_choice as parse_beads
    bead_kinds = parse_beads(beads) if beads not in (None, "") else ()
    size_px = _int(stitched_size, "見本画像の大きさ")
    st = StitchSettings(width=w, height=h, tile=_int(tile, "タイルの大きさ"), shape=(shape or DEFAULT_SHAPE),
                        border=DEFAULT_BORDER if b is None else b, stitch_ground=bool(stitch_ground),
                        floss=parse_floss(floss), border_color=(border_color or None), fabric=(fabric or None),
                        pdf=bool(pdf), pdf_paper=(pdf_paper or "a4"), stitched=frames,
                        stitched_size=STITCHED_SIZE if size_px is None else size_px,
                        stitch_set=(stitch_set or None), pdf_shop=(pdf_shop or None),
                        pdf_finished=(pdf_finished or "sell-small"), pdf_contact=(pdf_contact or None),
                        beads=bead_kinds)
    if pdf_paper and not (st.pdf or st.stitch_set):
        raise PatternError("--pdf-paper は --pdf（図案の PDF）か --stitch-set（配色の組の図案）と一緒に使います")
    if pdf_shop and not (st.pdf or st.stitch_set):
        raise PatternError("--pdf-shop は --pdf（図案の PDF）か --stitch-set（配色の組の図案）と一緒に使います")
    if (pdf_finished or pdf_contact) and not pdf_shop:
        raise PatternError("--pdf-finished・--pdf-contact は --pdf-shop（ショップの名前）と一緒に使います")
    if size_px is not None and not frames:
        raise PatternError("--stitched-size は --stitched（刺したように見える見本画像）と一緒に使います")
    st.validate()
    return st


# ---- タイル ----

def _try_tile(key: str, size: int, dot_line: int, density: int | None):
    m = MOTIFS[key]
    if size < m.min_pixel:
        return None
    try:
        return m.pixel(size, dot_line, pixel_density(key, size, density))
    except MotifError:
        return None


def _near_multiples(n: int, step: int) -> list[int]:
    lo = n // step * step
    return [v for v in (lo, lo + step) if v > 0 and v != n]


def choose_tile(key: str, st: StitchSettings, dot_line: int, density: int | None):
    """(タイルの大きさ, 番号の配列, 警告)。指定が無いときは、16〜64 目でこの文様に描けて、幅と高さの短いほうに 2 回以上並ぶ
    大きさのうち、幅と高さを割り切るいちばん大きい物（大きいほうが形が分かりやすく、孤立した目も減る）。
    割り切る物が無ければ 16・32・48 のうち使えるいちばん大きい物（端でタイルが切れるので警告）。"""
    m = MOTIFS[key]
    warnings = []
    if st.tile is not None:
        size = st.tile
        if size < m.min_pixel:
            raise PatternError(f"この文様のタイルは {m.min_pixel} 目からです（今は {size}）")
        try:
            tile = m.pixel(size, dot_line, pixel_density(key, size, density))
        except MotifError as e:
            ok = [s for s in range(max(1, size - 16), size + 17) if _try_tile(key, s, dot_line, density) is not None]
            near = sorted(ok, key=lambda s: (abs(s - size), s))[:2]
            hint = f"（近い大きさ: {'・'.join(str(s) for s in sorted(near))}）" if near else ""
            raise PatternError(f"{e}{hint}") from None
    else:
        valid = [s for s in range(TILE_RANGE[0], TILE_RANGE[1] + 1) if _try_tile(key, s, dot_line, density) is not None]
        if not valid:
            raise PatternError(f"この文様は {TILE_RANGE[0]}〜{TILE_RANGE[1]} 目のタイルに描けません（--stitch-tile で大きさを決めてください）")
        pool = [s for s in valid if 2 * s <= min(st.width, st.height)] or valid
        fits = [s for s in pool if st.width % s == 0 and st.height % s == 0]
        common = [s for s in pool if s in (16, 32, 48)]
        size = max(fits) if fits else (max(common) if common else max(pool))
        tile = _try_tile(key, size, dot_line, density)
    for n, what in ((st.width, "幅"), (st.height, "高さ")):
        if n % size:
            near = _near_multiples(n, size)
            warnings.append(f"マス目の{what} {n} 目はタイル {size} 目で割り切れないので、端でタイルが途中で切れます"
                            f"（割り切れる近い数: {'・'.join(str(v) for v in near)}）")
    return size, np.asarray(tile, dtype=np.uint8), warnings


def tiled(tile: np.ndarray, width: int, height: int) -> np.ndarray:
    """タイルを並べて width × height にする（割り切れないときは、はみ出しを左右・上下に半分ずつにする）。"""
    t = tile.shape[0]
    ny, nx = -(-height // t), -(-width // t)
    big = np.tile(tile, (ny, nx))
    oy, ox = (ny * t - height) // 2, (nx * t - width) // 2
    return big[oy:oy + height, ox:ox + width]


# ---- 形 ----

def shape_masks(width: int, height: int, shape: str, border: int) -> tuple[np.ndarray, np.ndarray]:
    """全体（幅 + 縁 × 2）の上の (柄を置く所, 縁)。円は目の中心が楕円の中（境目を含む）の目。"""
    tw, th = width + 2 * border, height + 2 * border
    ys, xs = np.mgrid[0:th, 0:tw]
    if shape == "square":
        inner = (xs >= border) & (xs < border + width) & (ys >= border) & (ys < border + height)
        outer = np.ones((th, tw), dtype=bool)
    else:
        dx = xs.astype(np.float64) + 0.5 - tw / 2
        dy = ys.astype(np.float64) + 0.5 - th / 2
        inner = (dx / (width / 2)) ** 2 + (dy / (height / 2)) ** 2 <= 1.0
        outer = (dx / (width / 2 + border)) ** 2 + (dy / (height / 2 + border)) ** 2 <= 1.0
    return inner, outer & ~inner


def isolated_mask(index: np.ndarray) -> np.ndarray:
    """刺す目（番号が 0 でない）のうち、上下左右ななめの 8 目に同じ番号が無い目。"""
    h, w = index.shape
    p = np.zeros((h + 2, w + 2), dtype=index.dtype)
    p[1:-1, 1:-1] = index
    same = np.zeros((h, w), dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                same |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] == index
    return (index != 0) & ~same


# ---- 絵 ----

def stitch_png(index: np.ndarray, palette: list) -> bytes:
    """番号 0 を透明にしたインデックスカラーの PNG。"""
    img = Image.fromarray(np.ascontiguousarray(index, dtype=np.uint8), mode="P")
    flat = [int(v) for c in palette for v in c]
    img.putpalette(flat + [0] * (768 - len(flat)))
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, transparency=0)
    return buf.getvalue()


def preview_rgb(index: np.ndarray, palette: list, scale: int = PREVIEW_SCALE, every: int = GRID_EVERY) -> np.ndarray:
    """1 目を scale 画素に拡大した RGB（番号 0 は布の色 ＝ palette[0]）。every 目ごとに薄い線（布が明るければ暗く、暗ければ明るく）。"""
    lut = np.asarray(palette, dtype=np.uint8)
    h, w = index.shape
    rows = np.arange(h * scale) // scale
    cols = np.arange(w * scale) // scale
    rgb = lut[index][rows][:, cols]
    fabric = lut[0].astype(np.float64)
    lum = float(fabric @ np.array([0.299, 0.587, 0.114]))
    ink = np.uint16(0 if lum >= 128 else 255)
    line_r = np.zeros(h * scale, dtype=bool)
    line_c = np.zeros(w * scale, dtype=bool)
    line_r[::every * scale] = True
    line_c[::every * scale] = True
    line_r[-1] = line_c[-1] = True
    sel = line_r[:, None] | line_c[None, :]
    mixed = (rgb.astype(np.uint16) * 3 + ink) // 4
    rgb[sel] = mixed[sel].astype(np.uint8)
    return rgb


def size_table(total_w: int, total_h: int) -> list[dict]:
    out = []
    for c in COUNTS:
        iw, ih = total_w / c, total_h / c
        out.append({"count": c, "inch": [round(iw, 2), round(ih, 2)], "cm": [round(iw * 2.54, 1), round(ih * 2.54, 1)]})
    return out


def make_stitch(key: str, name: str, st: StitchSettings, colors, dot_line: int, density: int | None,
                out_name: str) -> tuple[dict, dict, list[str]]:
    """(ファイル（出力名の後ろ → 中身）, 記録（JSON と同じ中身）, 警告)。colors は地・柄の RGB。
    st.stitch_set があれば、ふつうの出力は組の 1 番の配色で作り、組の PDF と表紙（`stitch_set.py`）も足す。"""
    st.validate()
    set_name = st.stitch_set
    if set_name:
        from .stitch_set import first_colorway_settings
        st = first_colorway_settings(st)
    size, tile, warnings = choose_tile(key, st, dot_line, density)
    bg, fg = colors
    floss = list(st.floss or ())
    floss += [None] * (3 - len(floss))

    def thread(code, rgb, role_hex):
        if code:
            k, e = floss_entry(code)
            return {"floss": k, "floss_name": e["name"], "floss_name_ja": e["name_ja"], "hex": e["hex"]}
        return {"hex": role_hex if role_hex else hex_color(rgb)}

    roles = {}
    if st.stitch_ground:
        roles["ground"] = thread(floss[2], bg, None)
    roles["figure"] = thread(floss[0], fg, None)
    if st.border > 0:
        if floss[1]:
            roles["border"] = thread(floss[1], None, None)
        elif st.floss:
            roles["border"] = dict(roles["figure"])
        else:
            roles["border"] = {"hex": hex_color(parse_color(st.border_color)) if st.border_color else hex_color(fg)}
    fabric_hex = hex_color(parse_color(st.fabric)) if st.fabric else hex_color(bg)

    # 同じ糸（同じ番号か、番号が無く同じ色）は 1 つの番号にまとめる
    threads: list[dict] = []
    role_index = {}
    for role, t in roles.items():
        ident = ("floss", t["floss"]) if "floss" in t else ("hex", t["hex"])
        for i, other in enumerate(threads):
            if other["_id"] == ident:
                other["roles"].append(role)
                role_index[role] = i + 1
                break
        else:
            threads.append({"_id": ident, "roles": [role], **t})
            role_index[role] = len(threads)

    tw, th = st.width + 2 * st.border, st.height + 2 * st.border
    inner, ring = shape_masks(st.width, st.height, st.shape, st.border)
    pat = np.zeros((th, tw), dtype=np.uint8)
    pat[st.border:st.border + st.height, st.border:st.border + st.width] = tiled(tile, st.width, st.height)
    index = np.zeros((th, tw), dtype=np.uint8)
    index[inner & (pat == FG)] = role_index["figure"]
    if st.stitch_ground:
        index[inner & (pat == BG)] = role_index["ground"]
    if st.border > 0:
        index[ring] = role_index["border"]

    lone = isolated_mask(index)
    palette = [parse_color(fabric_hex)] + [parse_color(t["hex"]) for t in threads]
    color_info = []
    for i, t in enumerate(threads, start=1):
        entry = {k: v for k, v in t.items() if k != "_id"}
        entry["index"] = i
        entry["stitches"] = int(np.count_nonzero(index == i))
        entry["isolated"] = int(np.count_nonzero(lone & (index == i)))
        color_info.append(entry)
    total = int(np.count_nonzero(index))
    n_lone = int(np.count_nonzero(lone))
    ys, xs = np.nonzero(lone)
    if n_lone:
        warnings.append(f"孤立した目（上下左右ななめに同じ色が無い 1 目）が {n_lone} 目あります。"
                        f"刺しにくいので、{out_name}_stitch.json の isolated.positions の場所を見て、直すかそのままにするか決めてください")

    names = [out_name + s for s in ("_stitch.png", "_stitch_preview.png", "_stitch.json")]
    if st.pdf:
        names.append(out_name + "_stitch.pdf")
    if st.stitched:
        from .stitched import file_suffix
        names += [out_name + file_suffix(f) for f in st.stitched]
    if set_name:
        names += [out_name + "_set.pdf", out_name + "_set_cover.png"]
    for k in st.beads:
        names += [out_name + f"_beads_{k}.png", out_name + f"_beads_{k}.txt"]
    info = {
        "app": "pattern", "kind": "stitch", "version": 1, "motif": key, "name": name,
        "stitch": {"width": st.width, "height": st.height, "total": [tw, th], "shape": st.shape, "border": st.border,
                   "tile": size, "tile_density": pixel_density(key, size, density),
                   "ground": "stitched" if st.stitch_ground else "skipped"},
        "fabric": fabric_hex,
        "brand": "DMC" if st.floss else None,
        "colors": color_info,
        "stitches": total,
        "isolated": {"count": n_lone, "positions": [[int(x), int(y)] for y, x in zip(ys.tolist(), xs.tolist())]},
        "sizes": size_table(tw, th),
        "note": SCREEN_NOTE if st.floss else "画面の色は目安です。",
        "files": names,
    }
    pdf_bytes = None
    if st.pdf:
        from . import catalog
        from .pdf import stitch_pdf
        pdf_bytes, pdf_record = stitch_pdf(index, palette, info, catalog.load_catalog()[key], st.pdf_paper,
                                           seller=st.seller())
        info["pdf"] = pdf_record
    stitched_files = {}
    if st.stitched:
        from .stitched import NOTE as STITCHED_NOTE, file_suffix, stitched_png
        cells = {}
        for f in st.stitched:
            stitched_files[file_suffix(f)], cells[f] = stitched_png(index, palette, f, st.stitched_size)
        info["stitched"] = {"frames": list(st.stitched), "size": [st.stitched_size, st.stitched_size], "cell_px": cells,
                            "note": STITCHED_NOTE}
    set_files = {}
    if set_name:
        from .stitch_set import make_set
        set_files, info["set"], set_warnings = make_set(key, set_name, index, role_index, tile, st, info)
        warnings += set_warnings
    bead_files = {}
    if st.beads:
        from . import catalog
        from .beads import make_beads
        bead_names = [f"Background {fabric_hex}"] + [
            f"DMC {t['floss']} {t['floss_name']}" if "floss" in t else t["hex"] for t in threads]
        bead_files, info["beads"] = make_beads(index, palette, bead_names, st.beads,
                                               catalog.load_catalog()[key].get("name_en", key))
    if warnings:
        info["warnings"] = warnings
    files = {
        "_stitch.png": stitch_png(index, palette),
        "_stitch_preview.png": _encode_rgb(preview_rgb(index, palette)),
        "_stitch.json": (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    }
    if pdf_bytes is not None:
        files["_stitch.pdf"] = pdf_bytes
    files.update(stitched_files)
    files.update(set_files)
    files.update(bead_files)
    return files, info, warnings


def _encode_rgb(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()
