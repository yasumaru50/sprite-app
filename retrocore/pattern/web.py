"""Pattern App のブラウザ版（`apps/pattern/web/template.html`）から呼ぶ入口。中身は CLI と同じ関数を使う。

画面と Python のやりとりは JSON の文字列（Pyodide の Web Worker から呼ぶ）。返す JSON は `{"ok": true, ...}` か
`{"ok": false, "error": "画面に出す言葉", "detail": "環境とトレースバック（思いがけないエラーのときだけ）"}`。

- `spec()`: 画面に埋め込む文様・配色の一覧と既定値（`tools/build_pattern_web.py` が使う。文様は地域ごとにまとめる）
- `thumbs_for_web()`: 一覧の小さな見本（2 × 2 に並べた SVG。今の色で）
- `palette_read_for_web()`: パレットのファイル（`.gpl`・`.hex`・`.png`）を読む（CLI の `--palette` と同じ読み方）
- `pattern_for_web()`: 1 つの文様の出力（CLI の `python -m apps.pattern <文様>` と同じファイルと、全部を入れた ZIP。
  クロスステッチのマス目（`--stitch`）も）
- `colorways_for_web()`: 色違いのまとめ（CLI の `--colorways`・`--colorways-file`・`--swap`・`--zip` と同じ ZIP）

ファイルの中身は CLI と同じ関数（`make_pattern()`・`make_colorway_pack()`・`zip_pack()`）で作るので、同じ設定ならバイト単位で同じになる。
"""

from __future__ import annotations

import base64
import json

import numpy as np

from . import catalog, render
from .colorways import (DEFAULT_PAPER, DEFAULT_PAPER_REPEAT, MAX_COLORWAYS, MAX_PAPER, PAPER_FORMATS, SETS,
                        load_colorways, make_colorway_pack, parse_colorway_text, select_colorways, with_swapped, zip_pack)
from .convert import (COLOR_PRESETS, DEFAULT_PIXEL_SIZES, DEFAULT_PNG_WIDTH, DEFAULT_PRESET, DEFAULT_SIZE,
                      MAX_PIXEL_SIZE, MAX_PNG_WIDTH, PatternError, PatternSettings, hex_color, make_pattern, parse_color)
from .motifs import MOTIFS
from .pdf import DEFAULT_PAPER as PDF_DEFAULT_PAPER, PAPERS as PDF_PAPERS
from .stitched import (CHOICES as STITCHED_CHOICES, DEFAULT_CHOICE as STITCHED_DEFAULT, DEFAULT_SIZE as STITCHED_SIZE,
                       FRAMES as STITCHED_FRAMES, SIZE_RANGE as STITCHED_SIZE_RANGE)
from .stitch_set import load_sets
from .stitch import (DEFAULT_BORDER, DEFAULT_SHAPE, MAX_BORDER, MAX_STITCH, SHAPES, load_floss, stitch_from_values)

# 一覧のまとめ方（画面の見出し, catalog.json の region の始まり）。どれにも合わない文様は「そのほか」に入る
REGION_GROUPS: tuple[tuple[str, str], ...] = (
    ("和柄（日本）", "日本"),
    ("古代ギリシャ", "古代ギリシャ"),
    ("イスラム幾何学", "イスラム幾何学"),
    ("ケルト", "ケルト"),
    ("ヨーロッパの織物・編み物", "ヨーロッパ"),
)
OTHER_GROUP = "そのほか"
THUMB_SIZE = 48         # 一覧の見本の 1 つのタイルの幅（SVG の単位。画面では CSS で大きさを決める）


def region_groups() -> list[dict]:
    """文様を地域ごとにまとめた一覧（見出しの順。中は MOTIFS の順）。"""
    cat = catalog.load_catalog()
    groups: dict[str, list[str]] = {label: [] for label, _ in REGION_GROUPS}
    for key in MOTIFS:
        region = cat[key]["region"]
        label = next((lb for lb, prefix in REGION_GROUPS if region.startswith(prefix)), OTHER_GROUP)
        groups.setdefault(label, []).append(key)
    return [{"label": label, "keys": keys} for label, keys in groups.items() if keys]


def spec() -> dict:
    """画面に埋め込む一覧と既定値（CLI の既定と同じ）。"""
    cat = catalog.load_catalog()
    motifs = []
    for key, m in MOTIFS.items():
        c = cat[key]
        motifs.append({"key": key, "name": c["name"], "reading": c["reading"], "name_en": c["name_en"],
                       "region": c["region"], "meaning": c["meaning"], "density_help": m.density_help,
                       "default_density": m.default_density, "default_line": m.default_line,
                       "pixel_step": m.pixel_step, "density_is_count": m.density_is_count, "min_pixel": m.min_pixel})
    return {
        "motifs": motifs, "groups": region_groups(),
        "presets": [{"key": k, "label": v[2], "ground": v[0], "figure": v[1]} for k, v in COLOR_PRESETS.items()],
        "default_preset": DEFAULT_PRESET,
        "colorways": [{"key": k, "name": v["name"], "name_en": v["name_en"], "set": v["set"],
                       "ground": v["ground"], "figure": v["figure"]} for k, v in load_colorways().items()],
        "sets": [{"key": k, "label": v} for k, v in SETS.items()],
        "defaults": {"size": DEFAULT_SIZE, "png_width": DEFAULT_PNG_WIDTH, "pixel_sizes": list(DEFAULT_PIXEL_SIZES),
                     "dot_line": 1, "paper": DEFAULT_PAPER, "paper_repeat": DEFAULT_PAPER_REPEAT,
                     "paper_format": PAPER_FORMATS[0]},
        "limits": {"png_width": [16, MAX_PNG_WIDTH], "pixel_size": [1, MAX_PIXEL_SIZE], "density": [1, 12],
                   "dot_line": [1, 8], "paper": [256, MAX_PAPER], "paper_repeat": [1, 32], "colorways": MAX_COLORWAYS},
        "paper_formats": list(PAPER_FORMATS),
        "stitch": {"shapes": [{"key": k, "label": v} for k, v in SHAPES.items()], "default_shape": DEFAULT_SHAPE,
                   "default_border": DEFAULT_BORDER, "max_stitch": MAX_STITCH, "max_border": MAX_BORDER,
                   "floss": [{"code": k, "name": v["name"], "name_ja": v["name_ja"], "hex": v["hex"]}
                             for k, v in load_floss().items()],
                   "pdf_papers": list(PDF_PAPERS), "default_pdf_paper": PDF_DEFAULT_PAPER,
                   "stitched_choices": list(STITCHED_CHOICES), "stitched_frames": dict(STITCHED_FRAMES),
                   "default_stitched": STITCHED_DEFAULT, "default_stitched_size": STITCHED_SIZE,
                   "stitched_size_range": list(STITCHED_SIZE_RANGE),
                   "sets": [{"key": k, "label": f"{v['name']}（{len(v['colorways'])} 通り）"}
                            for k, v in load_sets()["sets"].items()]},
    }


# ---- 共通 ----

def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _fail(exc: BaseException) -> str:
    if isinstance(exc, PatternError):
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)
    from ..sprite.convert import error_detail
    msg = f"思いがけないエラーで作れませんでした（{type(exc).__name__}: {exc}）"
    return json.dumps({"ok": False, "error": msg, "detail": error_detail(exc)}, ensure_ascii=False)


def _int(value, name: str, default=None):
    if value is None or value == "":
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        raise PatternError(f"{name}は数で書いてください（{value!r}）") from None
    if f != int(f):
        raise PatternError(f"{name}は整数で書いてください（{value!r}）")
    return int(f)


def _float(value, name: str):
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise PatternError(f"{name}は数で書いてください（{value!r}）") from None


def _pixel_sizes(value) -> tuple[int, ...]:
    """ドット絵の大きさ。CLI の --pixel-sizes と同じ「16,32,48」の文字か、数の並び。"""
    if value is None:
        return DEFAULT_PIXEL_SIZES
    parts = value.split(",") if isinstance(value, str) else list(value)
    try:
        return tuple(int(str(v).strip()) for v in parts if str(v).strip())
    except ValueError:
        raise PatternError(f"ドット絵の大きさは整数をカンマで区切って書いてください（{value!r}）") from None


def _base_settings(d: dict) -> PatternSettings:
    """形の設定（色を除く）。CLI の _settings() と同じ。"""
    motif = d.get("motif")
    if motif not in MOTIFS:
        raise PatternError(f"知らない文様です: {motif}")
    return PatternSettings(motif=motif, size=_int(d.get("size"), "タイルの幅", DEFAULT_SIZE),
                           line=_float(d.get("line"), "線の太さ"), density=_int(d.get("density"), "密度"),
                           dot_line=_int(d.get("dot_line"), "ドット絵の線の太さ", 1),
                           pixel_sizes=_pixel_sizes(d.get("pixel_sizes")),
                           png_width=_int(d.get("png_width"), "PNG の幅", DEFAULT_PNG_WIDTH))


def _palette_array(values) -> np.ndarray:
    return np.array([parse_color(v) for v in values], dtype=np.uint8).reshape(-1, 3)


def settings_from_json(d: dict) -> PatternSettings:
    """画面の設定 → PatternSettings（CLI の run_one() と同じ組み立て）。

    色は color_mode で決める: "preset"（preset）・"colors"（colors = [地, 柄]）・"palette"（palette = 読んだ色の並び、
    palette_name・pick = [地の番号, 柄の番号] か null）。

    クロスステッチのマス目は stitch = {"size": "64" か "64x48", "tile", "shape", "border", "border_color", "ground"（地も刺す）,
    "floss": "柄,縁,地", "fabric", "pdf"（図案の PDF も作る）, "pdf_paper", "stitched"（見本画像の形 hoop・plain・both か null）,
    "stitched_size", "set"（配色の組の名前か null）}（CLI の --stitch・--stitch-tile・--shape・--border・--border-color・--stitch-ground・--floss・--fabric・
    --pdf・--pdf-paper・--stitched・--stitched-size・--stitch-set と同じ）。"""
    s = _base_settings(d)
    mode = d.get("color_mode", "preset")
    if mode == "preset":
        s.preset = d.get("preset") or DEFAULT_PRESET
    elif mode == "colors":
        cols = d.get("colors") or []
        if len(cols) != 2:
            raise PatternError("色は 地,柄 の 2 色を選んでください")
        s.colors = (str(cols[0]), str(cols[1]))
    elif mode == "palette":
        values = d.get("palette") or []
        if not values:
            raise PatternError("パレットのファイルを選んでください")
        s.palette = _palette_array(values)
        s.palette_name = d.get("palette_name") or None
        pick = d.get("pick")
        if pick is not None:
            pick = tuple(int(v) for v in pick)
            if len(pick) != 2:
                raise PatternError("パレットの番号は 地,柄 の 2 つを選んでください")
            s.pick = pick
    else:
        raise PatternError(f"知らない色の決め方です: {mode}")
    st = d.get("stitch")
    if st:
        s.stitch = stitch_from_values(st.get("size"), tile=st.get("tile"), shape=st.get("shape"), border=st.get("border"),
                                      border_color=st.get("border_color"), stitch_ground=bool(st.get("ground")),
                                      floss=st.get("floss"), fabric=st.get("fabric"), pdf=bool(st.get("pdf")),
                                      pdf_paper=st.get("pdf_paper"), stitched=st.get("stitched"),
                                      stitched_size=st.get("stitched_size"), stitch_set=st.get("set"))
    return s


def out_name(d: dict, default: str) -> str:
    name = str(d.get("out") or "").strip()
    bad = set('\\/:*?"<>|')
    name = "".join("_" if ch in bad or ord(ch) < 32 else ch for ch in name).strip(" .")
    return name or default


# ---- 入口 ----

def thumbs_for_web(colors_json: str) -> str:
    """一覧の小さな見本。{"ok": true, "thumbs": {文様: SVG の文字}}（タイルを 2 × 2 に並べた物。形は文様の既定）。"""
    try:
        bg, fg = (parse_color(c) for c in json.loads(colors_json))
        out = {}
        for key, m in MOTIFS.items():
            line = (m.default_line or 0) * THUMB_SIZE / 100
            w, h, prims = m.vector(float(THUMB_SIZE), line, m.default_density)
            out[key] = render.svg_sheet(w, h, prims, (bg, fg), nx=2, ny=2, pattern_id="t")
    except Exception as e:
        return _fail(e)
    return json.dumps({"ok": True, "thumbs": out}, ensure_ascii=False)


def palette_read_for_web(data: bytes, name: str) -> str:
    """パレットのファイルを読む。{"ok": true, "colors": ["#rrggbb", …（ファイルの順）], "pick": [地, 柄]}。
    pick は何も選ばないときに使う番号（いちばん暗い色を地・いちばん明るい色を柄。CLI と同じ）。"""
    from ..sprite.palette import PaletteError, palette_from_bytes
    try:
        cols = palette_from_bytes(bytes(data), name)
        if len(cols) < 2:
            raise PatternError("パレットに色が 2 つ以上要ります")
        lum = cols.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
        order = np.argsort(lum, kind="stable")
        pick = [int(order[0]), int(order[-1])]
    except PaletteError as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)
    except Exception as e:
        return _fail(e)
    return json.dumps({"ok": True, "colors": [hex_color(c) for c in cols.tolist()], "pick": pick}, ensure_ascii=False)


def pattern_for_web(settings_json: str) -> str:
    """1 つの文様の出力。{"ok": true, "info": …（CLI の .json と同じ）, "warnings": […], "sheet_svg": 並べた見本の SVG,
    "files": [{"name", "data"（base64）}], "zip": base64（全部のファイル。中は <出力名>/ の下）, "out": 出力名}。"""
    try:
        d = json.loads(settings_json)
        s = settings_from_json(d)
        name = out_name(d, s.motif)
        res = make_pattern(s, name)
        files = {name + suffix: data for suffix, data in res.files.items()}
        return json.dumps({
            "ok": True, "out": name, "info": res.info, "warnings": res.warnings,
            "sheet_svg": res.files["_sheet.svg"].decode("utf-8"),
            "files": [{"name": k, "data": _b64(v)} for k, v in files.items()],
            "zip": _b64(zip_pack(files, name)),
        }, ensure_ascii=False)
    except Exception as e:
        return _fail(e)


def pick_colorways(d: dict):
    """選んだ配色（keys）・自分の配色（custom。配色のファイルと同じ書き方）・入れ替え（swap）から並びを作る（CLI と同じ順）。"""
    cws = []
    keys = [k for k in d.get("keys") or [] if k]
    if keys:
        cws += select_colorways(",".join(keys))
    custom = d.get("custom") or ""
    if custom.strip():
        cws += parse_colorway_text(custom)
    if not cws:
        raise PatternError("配色を 1 つ以上選んでください")
    return with_swapped(cws) if d.get("swap") else cws


def colorways_for_web(settings_json: str) -> str:
    """色違いのまとめ。{"ok": true, "preview": preview.png の base64, "zip": base64, "zip_name": "<フォルダ>.zip",
    "count": 配色の数, "file_count": ファイルの数, "warnings": […], "colorways": [番号ごとの配色]}。
    ZIP は CLI の --zip と同じ中身（フォルダの名前が同じなら同じバイト）。"""
    try:
        d = json.loads(settings_json)
        s = _base_settings(d)
        cws = pick_colorways(d)
        paper = _int(d.get("paper"), "デジタルペーパーの一辺", DEFAULT_PAPER)
        repeat = _int(d.get("paper_repeat"), "デジタルペーパーの並べる回数", DEFAULT_PAPER_REPEAT)
        fmt = d.get("paper_format") or PAPER_FORMATS[0]
        pack = make_colorway_pack(s, cws, paper=paper or None, paper_repeat=repeat, paper_format=fmt)
        folder = out_name(d, f"{s.motif}_colorways")
        return json.dumps({
            "ok": True, "preview": _b64(pack.files["preview.png"]), "zip": _b64(zip_pack(pack.files, folder)),
            "zip_name": folder + ".zip", "count": len(cws), "file_count": len(pack.files), "warnings": pack.warnings,
            "colorways": pack.info["colorways"],
        }, ensure_ascii=False)
    except Exception as e:
        return _fail(e)
