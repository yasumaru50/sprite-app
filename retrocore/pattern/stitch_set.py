"""配色の組の図案（`--stitch-set`）: 1 つの図案を、組の全部の配色で 1 つの PDF と表紙の画像にまとめる。

配色の組は `stitch_sets.json`（布の色・柄の糸・縁の糸の DMC の番号。目安の色は自分で決めた値で、公式の値ではない）。
文様ごとの組（`motif` がある組。例: `asanoha12`）は、その文様に合わせて選んだ配色で、`tile` があれば
`--stitch-tile` を書かないときにそのタイルの大きさで作る（ほかの文様に使うと警告）。
記号の図は配色が違っても同じなので 1 つだけ入れ、配色ごとの糸の番号を表にする。

出すファイル（`<出力名>` の後ろ）:

- `_set_cover.png`: 表紙（2000 × 2000 画素の正方形。売り場の商品画像の 1 枚目に使える）。上に文様の名前（漢字と英字）、
  その下に 4 列 × 3 行の四角に、配色ごとの文様の絵（SVG と同じベクターの柄を布と柄の糸の色で描き、1 つの四角にタイルを
  縦横 `COVER_REPS` 回ずつ並べた物）を隙間なく並べる（配色の名前や番号は書かない。番号は左上から右へ、上の行から順で、
  PDF の配色の表と同じ）。刺したように見える見本は PDF の 3 ページ目にある。但し書きの行は書かない（利用者の決定）
- `_set.pdf`: 図案の PDF（英語）。表紙（上の画像）・文様の由来・配色の表（6 通りで 1 ページ。糸の束の数の目安も）・記号の図・
  配色ごとの色の図・大きさと用意する物と刺し方・利用の決まり（`--pdf-shop` があれば、その名前を入れた本番の英文。
  無ければ仮の英文）

文字は、フォントのファイルを読まずに `cover_glyphs.json`（`tools/make_cover_glyphs.py` で作った文字の形。しっぽり明朝・OFL）を
並べて書く（CLI とブラウザ版で同じバイトにするため）。漢字の形が無い文様は、漢字の行を書かずに警告する。
計算は NumPy の足し算・掛け算と切り捨てだけ（`stitched.py` と同じ決まり）。
"""

from __future__ import annotations

import base64
import io
import json
import zlib
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .convert import PatternError, parse_color

SETS_PATH = Path(__file__).with_name("stitch_sets.json")
GLYPHS_PATH = Path(__file__).with_name("cover_glyphs.json")

COVER_SIZE = 2000             # 表紙の一辺（画素）
COVER_PDF_SCALE = 2           # PDF に入れる表紙は 1/2（1000 画素。PDF を小さくするため）
COLS, ROWS = 4, 3
CELL_PX = 450                 # 見本の四角の一辺（画素）
CELL_STITCH_PX = 9            # 見本の 1 目の画素（50 × 50 目）
GAP_X, ROW_H = 0, CELL_PX     # 四角は隙間なくくっつける（四角の中に文字は書かない）
GRID_TOP = 490
COVER_REPS = 2                # 表紙の四角 1 つに、文様のタイルを縦横 2 回ずつ並べる
COVER_MIN_LINE = 2.0          # 表紙の線の太さ（タイルの幅に対する %）の下限。線の細い文様（麻の葉）が小さく描いても見えるように
PAPER = (245, 242, 236)       # 表紙の地（少し温かい白）
INK = (43, 41, 38)            # 文字（墨色）
ACCENT = (168, 134, 78)       # 線と番号（くすんだ金）
MUTED = (120, 114, 106)
NOTE = "表紙の四角は、文様のベクターの柄を布と柄の糸の色で描いた絵です（刺した見た目は PDF の 3 ページ目。布と糸の色は目安）。"


@lru_cache(maxsize=1)
def load_sets() -> dict:
    return json.loads(SETS_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _glyphs() -> dict:
    return json.loads(GLYPHS_PATH.read_text(encoding="utf-8"))


def set_names() -> list[str]:
    return list(load_sets()["sets"])


def set_entry(name: str) -> dict:
    """配色の組を確かめて返す（布の名前・糸の番号が表にあること・柄と縁の糸が違うこと）。"""
    from .stitch import floss_entry
    data = load_sets()
    if name not in data["sets"]:
        raise PatternError(f"知らない配色の組です: {name}（{', '.join(data['sets'])} から選ぶ）")
    entry = data["sets"][name]
    for i, cw in enumerate(entry["colorways"], start=1):
        if cw["fabric"] not in data["fabrics"]:
            raise PatternError(f"配色の組 {name} の {i} 番の布 {cw['fabric']} が stitch_sets.json の fabrics にありません")
        keys = [floss_entry(c)[0] for c in cw["floss"]]
        if len(keys) != 2 or keys[0] == keys[1]:
            raise PatternError(f"配色の組 {name} の {i} 番は、柄と縁に違う糸の番号を 1 つずつ書いてください")
    if not 1 <= len(entry["colorways"]) <= COLS * ROWS:
        raise PatternError(f"配色の組は 1〜{COLS * ROWS} 通りにしてください（{name} は {len(entry['colorways'])} 通り）")
    if "motif" in entry:
        from . import catalog
        if entry["motif"] not in catalog.load_catalog():
            raise PatternError(f"配色の組 {name} の文様 {entry['motif']} が文様の一覧にありません")
    if "tile" in entry and not (isinstance(entry["tile"], int) and entry["tile"] > 0):
        raise PatternError(f"配色の組 {name} の tile（タイルの大きさ）は正の整数にしてください")
    return entry


def colorways(name: str) -> list[dict]:
    """番号・名前・布・柄と縁の糸（番号・名前・目安の色）の一覧。"""
    from .stitch import floss_entry
    data = load_sets()
    out = []
    for i, cw in enumerate(set_entry(name)["colorways"], start=1):
        fab = data["fabrics"][cw["fabric"]]
        threads = []
        for code in cw["floss"]:
            k, e = floss_entry(code)
            threads.append({"floss": k, "floss_name": e["name"], "floss_name_ja": e["name_ja"], "hex": e["hex"]})
        out.append({"no": i, "name": cw["name"], "name_en": cw["name_en"],
                    "fabric": {"key": cw["fabric"], "name_en": fab["name_en"], "name_ja": fab["name_ja"], "hex": fab["hex"]},
                    "figure": threads[0], "border": threads[1]})
    return out


def first_colorway_settings(st):
    """組の 1 番の配色で、ふつうの出力（_stitch.png など）を作るための設定。組に tile（その文様に合うタイルの大きさ）が
    あって --stitch-tile を書いていなければ、そのタイルの大きさにする。"""
    cw = colorways(st.stitch_set)[0]
    tile = st.tile if st.tile is not None else set_entry(st.stitch_set).get("tile")
    return replace(st, stitch_set=None, floss=(cw["figure"]["floss"], cw["border"]["floss"]), fabric=cw["fabric"]["hex"],
                   border_color=None, tile=tile)


def palette_of(cw: dict) -> list[tuple[int, int, int]]:
    """[布, 柄（番号 1）, 縁（番号 2）] の色。"""
    return [parse_color(cw["fabric"]["hex"]), parse_color(cw["figure"]["hex"]), parse_color(cw["border"]["hex"])]


# ---- 文字 ----

def _glyph_alpha(g: dict) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(g["data"]))
    return np.frombuffer(raw, dtype=np.uint8).reshape(g["h"], g["w"]).astype(np.float64) / 255.0


def has_glyphs(kind: str, text: str) -> bool:
    gl = _glyphs()["sets"][kind]["glyphs"]
    return all(ch in gl for ch in text)


def text_px(kind: str, text: str, tracking: float = 0.0) -> float:
    gs = _glyphs()["sets"][kind]
    gl, size = gs["glyphs"], gs["size"]
    return sum(gl[ch]["advance"] for ch in text) + tracking * size * max(0, len(text) - 1)


def draw_text(img: np.ndarray, x: float, baseline: int, text: str, kind: str, color, *, tracking: float = 0.0,
              align: str = "left"):
    """img（float64 の RGB）に文字を書く。x は左端（align が center なら中心）。tracking は文字の間（文字の大きさの何倍）。"""
    gs = _glyphs()["sets"][kind]
    gl, size = gs["glyphs"], gs["size"]
    if align == "center":
        x -= text_px(kind, text, tracking) / 2.0
    elif align == "right":
        x -= text_px(kind, text, tracking)
    col = np.asarray(color, dtype=np.float64)[None, None, :]
    h, w = img.shape[:2]
    for ch in text:
        g = gl[ch]
        if g.get("data"):
            x0 = int(np.floor(x + 0.5)) + g["left"]
            y0 = baseline + g["top"]
            a = _glyph_alpha(g)
            ya, yb, xa, xb = max(0, y0), min(h, y0 + g["h"]), max(0, x0), min(w, x0 + g["w"])
            if ya < yb and xa < xb:
                a = a[ya - y0:yb - y0, xa - x0:xb - x0][:, :, None]
                img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1.0 - a) + col * a
        x += g["advance"] + tracking * size


def _hline(img, x0: int, x1: int, y: int, thick: int, color):
    img[y:y + thick, x0:x1] = np.asarray(color, dtype=np.float64)


# ---- 表紙 ----

def cover_index(tile: np.ndarray, border: int) -> np.ndarray:
    """見本の四角のマス目（50 × 50 目。図案と同じタイルを並べ、四角に切って縁を足す。番号 1 は柄・2 は縁）。"""
    from .motifs import FG
    from .stitch import shape_masks, tiled
    n = CELL_PX // CELL_STITCH_PX
    b = min(border, 2)
    inner_n = n - 2 * b
    inner, ring = shape_masks(inner_n, inner_n, "square", b)
    pat = np.zeros((n, n), dtype=np.uint8)
    pat[b:b + inner_n, b:b + inner_n] = tiled(tile, inner_n, inner_n)
    idx = np.zeros((n, n), dtype=np.uint8)
    idx[inner & (pat == FG)] = 1
    if b:
        idx[ring] = 2
    return idx


def smooth_cell(key: str, cw: dict) -> np.ndarray:
    """表紙の四角 1 つ（CELL_PX 四方の RGB の uint8）。文様の SVG と同じベクターの柄（既定の密度。線の太さは既定で、
    COVER_MIN_LINE % より細ければ COVER_MIN_LINE %）を、
    布の色を地・柄の糸の色を柄にして描き、タイルを縦横 COVER_REPS 回ずつ並べて切る。"""
    from .convert import DEFAULT_SIZE
    from .motifs import MOTIFS
    from .render import raster_tile
    m = MOTIFS[key]
    line = (max(m.default_line, COVER_MIN_LINE) if m.default_line is not None else 0) * DEFAULT_SIZE / 100
    width, height, prims = m.vector(float(DEFAULT_SIZE), line, m.default_density)
    pal = palette_of(cw)
    tile = raster_tile(width, height, prims, [pal[0], pal[1]], CELL_PX // COVER_REPS)
    th, tw = tile.shape[:2]
    return np.tile(tile, (-(-CELL_PX // th), -(-CELL_PX // tw), 1))[:CELL_PX, :CELL_PX]


def cover_rgb(key: str, meta: dict, cws: list[dict], cell_idx: np.ndarray, title_en: str) -> tuple[np.ndarray, list[str]]:
    """表紙（uint8 の RGB、2000 × 2000）と警告。"""
    from .pdf import ascii_text
    warnings = []
    s = COVER_SIZE
    img = np.empty((s, s, 3), dtype=np.float64)
    img[:] = np.asarray(PAPER, dtype=np.float64)
    margin = (s - (COLS * CELL_PX + (COLS - 1) * GAP_X)) // 2
    _hline(img, margin, s - margin, 70, 3, ACCENT)
    kanji = meta.get("name", "").split("（")[0]   # 「襷（二重の菱格子）」は「襷」だけ書く
    if kanji and has_glyphs("kanji", kanji):
        draw_text(img, s / 2, 262, kanji, "kanji", INK, tracking=0.16, align="center")
    else:
        warnings.append(f"表紙に「{kanji}」の漢字の形が無いので、漢字の行を書きませんでした"
                        "（tools/make_cover_glyphs.py で作り直すと書けます）")
    latin = ascii_text((meta.get("name_en") or key).split(" (")[0]).upper()
    draw_text(img, s / 2, 356, latin, "title", INK, tracking=0.32, align="center")
    sub = f"CROSS STITCH PATTERN  -  {title_en.upper()}"
    w = text_px("text", sub, 0.18)
    draw_text(img, s / 2, 428, sub, "text", MUTED, tracking=0.18, align="center")
    _hline(img, margin, int(s / 2 - w / 2 - 36), 416, 2, ACCENT)
    _hline(img, int(s / 2 + w / 2 + 36), s - margin, 416, 2, ACCENT)
    for i, cw in enumerate(cws):
        r, c = divmod(i, COLS)
        x0 = margin + c * (CELL_PX + GAP_X)
        y0 = GRID_TOP + r * ROW_H
        img[y0:y0 + CELL_PX, x0:x0 + CELL_PX] = smooth_cell(key, cw)
    _hline(img, margin, s - margin, 1882, 2, ACCENT)
    return np.floor(np.clip(img, 0.0, 255.0) + 0.5).astype(np.uint8), warnings


def half(arr: np.ndarray, k: int) -> np.ndarray:
    """k × k 画素ずつの平均で縮める（PDF に入れる表紙）。"""
    h, w = arr.shape[:2]
    a = arr[:h - h % k, :w - w % k].astype(np.float64).reshape(h // k, k, w // k, k, 3)
    return np.floor(a.mean(axis=(1, 3)) + 0.5).astype(np.uint8)


def encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# ---- まとめ ----

def make_set(key: str, set_name: str, index: np.ndarray, role_index: dict, tile: np.ndarray, st, info: dict
             ) -> tuple[dict, dict, list[str]]:
    """(ファイル（出力名の後ろ → 中身）, 記録, 警告)。index・role_index は 1 番の配色で作ったマス目。"""
    from . import catalog
    from .pdf import set_pdf
    meta = catalog.load_catalog()[key]
    entry = set_entry(set_name)
    cws = colorways(set_name)
    idx = np.zeros_like(index)
    idx[index == role_index["figure"]] = 1
    if "border" in role_index:
        idx[index == role_index["border"]] = 2
    cell_idx = cover_index(tile, st.border)
    cover, warnings = cover_rgb(key, meta, cws, cell_idx, entry["title_en"])
    if entry.get("motif") not in (None, key):
        other = catalog.load_catalog()[entry["motif"]]["name"]
        warnings.append(f"配色の組 {set_name} は「{other}」のために選んだ配色です（{meta['name']} にも使えますが、"
                        "布と糸の見え方は表紙で確かめてください）")
    counts = {"figure": int(np.count_nonzero(idx == 1)), "border": int(np.count_nonzero(idx == 2))}
    about = load_sets()["about_en"].get(key) or meta.get("meaning_en", "")
    pdf_bytes, pdf_record = set_pdf(idx, cws, counts, info, meta, about, half(cover, COVER_PDF_SCALE),
                                    cell_idx, entry["title_en"], st.pdf_paper, seller=st.seller())
    record = {
        "name": set_name, "title_en": entry["title_en"], "count": len(cws),
        "colorways": [{**cw, "stitches": counts} for cw in cws],
        "cover": {"size": [COVER_SIZE, COVER_SIZE], "grid": [COLS, ROWS], "cell_px": CELL_PX, "tile_reps": COVER_REPS},
        "pdf": pdf_record,
        "note": NOTE,
    }
    if "motif" in entry:
        record["motif"] = entry["motif"]
    files = {"_set_cover.png": encode_png(cover), "_set.pdf": pdf_bytes}
    return files, record, warnings
