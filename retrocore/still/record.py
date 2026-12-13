"""作り方の記録（Still App）。書き出した絵が、どの元の絵から・どの設定と工程で作られたかを、人が読める形で残す。

売り場（itch.io・Elgato・Etsy の図案など）で「AI なしで作った」ことを示すための記録で、2 つのファイルにする:

- 記録の絵（PNG）: 左から 元の絵（縮めたもの。使った範囲を赤い枠で囲む）・仕上がり（整数倍に拡大）・パレットの色見本
- 記録の文（.txt）: 元の絵と仕上がりのファイルの指紋（SHA-256）・初めの設定と変えた項目・工程の順に、したこと・パレット・警告

同じ元の絵・同じ設定からは、CLI（`--record`）でもブラウザ版（「作り方の記録を保存（ZIP）」）でも同じバイト列になる
（日時などは入れない。PNG は `convert.encode_indexed_png()` と同じく、標準ライブラリの zlib で自分で書く）。
変換の工程と出力（PNG・JSON）には関わらない。
"""

from __future__ import annotations

import hashlib
import struct
import zlib

import numpy as np

from . import dots as dots_mod
from . import photo as photo_mod

RECORD_VERSION = 1
# 記録の絵の決まり
THUMB_MAX = 480          # 元の絵を縮める大きさ（長い辺）
OUT_MIN = 240            # 仕上がりを拡大するとき、長い辺がこれ以上になる整数倍（大きい絵は 1 倍のまま）
MARGIN = 16              # まわりと絵の間の余白
SWATCH = 16              # パレットの色見本 1 色の大きさ
SWATCH_COLUMNS = 8       # 色見本の 1 行の色の数
BACKGROUND = (236, 236, 236)
FRAME = (230, 40, 30)    # 元の絵の、使った範囲の枠
BORDER = (96, 96, 96)    # 色見本・仕上がりのまわりの線

# 項目の名前（画面の表示と同じ言葉。convert.ITEMS の順）
ITEM_NAMES = {
    "orient": "写真の向き", "crop": "四角く切り抜く", "find_grid": "マス目の決め方", "width": "横のマス数",
    "aspect": "比率に合わせて切り抜く", "anchor": "切る位置", "max_size": "大きさの上限", "smooth": "色の塊をまとめる",
    "colors": "色数", "four_bit": "4096 色に丸める", "keep_darkest": "いちばん暗い色", "merge_similar": "似た色をまとめる",
    "dither": "ディザ", "tidy_dots": "孤立したドット", "tidy_pattern": "模様を整える", "outline": "輪郭の線",
    "canvas": "余白（キャンバス）",
}
SMOOTH_NAMES = {"off": "しない", "weak": "弱", "medium": "中", "strong": "強"}


# ---- 記録の絵 ----

def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)


def encode_rgb_png(rgb: np.ndarray) -> bytes:
    """フルカラー（RGB 8 ビット）の PNG。行のフィルタはなし、圧縮は 9（どこで作っても同じバイト列にするため）。"""
    a = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w = a.shape[:2]
    raw = np.concatenate([np.zeros((h, 1), np.uint8), a.reshape(h, w * 3)], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 9))
            + _chunk(b"IEND", b""))


def source_rgb(data: bytes, orient: bool) -> np.ndarray:
    """記録に載せる元の絵（変換と同じ読み方。向きを直す設定なら直し、透明は黒で埋める）。"""
    if orient:
        return photo_mod.decode_photo(data)[0]
    from .convert import decode_image
    return dots_mod.flatten_black(decode_image(data))


def shrink(rgb: np.ndarray, limit: int = THUMB_MAX) -> tuple[np.ndarray, int]:
    """長い辺が limit 以下になるよう、整数分の 1 に縮める（f×f の画素の平均。端は端の画素を伸ばして埋める）。(絵, f)。"""
    a = np.asarray(rgb, np.uint8)
    h, w = a.shape[:2]
    f = max(1, -(-max(h, w) // limit))
    if f == 1:
        return a, 1
    nh, nw = -(-h // f), -(-w // f)
    p = np.pad(a, ((0, nh * f - h), (0, nw * f - w), (0, 0)), mode="edge").astype(np.uint32)
    s = p.reshape(nh, f, nw, f, 3).sum(axis=(1, 3))
    return ((s + (f * f) // 2) // (f * f)).astype(np.uint8), f


def _frame(img: np.ndarray, box, color, width: int = 2) -> None:
    """img（書き換える）に、box（x0, y0, x1, y1。右下は含まない）の四角の線を引く。"""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, y0 = min(max(x0, 0), w - 1), min(max(y0, 0), h - 1)
    x1, y1 = min(max(x1, x0 + 1), w), min(max(y1, y0 + 1), h)
    t = max(1, min(width, (x1 - x0) // 2, (y1 - y0) // 2))
    img[y0:y0 + t, x0:x1] = color
    img[y1 - t:y1, x0:x1] = color
    img[y0:y1, x0:x0 + t] = color
    img[y0:y1, x1 - t:x1] = color


def _swatches(palette: np.ndarray) -> np.ndarray:
    """パレットの色見本（番号の順に、左から右・上から下。1 色 SWATCH 画素、色の間は 1 画素の線）。"""
    n = len(palette)
    cols = min(SWATCH_COLUMNS, max(1, n))
    rows = -(-n // cols)
    step = SWATCH + 1
    img = np.empty((rows * step + 1, cols * step + 1, 3), np.uint8)
    img[:] = BACKGROUND
    for i, c in enumerate(np.asarray(palette, np.uint8)):
        r, k = divmod(i, cols)
        y, x = r * step, k * step
        img[y:y + step + 1, x:x + step + 1] = BORDER
        img[y + 1:y + step, x + 1:x + step] = c
    return img


def record_image(src_rgb: np.ndarray, out_rgb: np.ndarray, palette: np.ndarray, area=None) -> np.ndarray:
    """記録の絵（RGB）。左から 元の絵（縮めたもの。area があれば使った範囲を赤い枠で囲む）・仕上がり・色見本。"""
    thumb, f = shrink(src_rgb)
    thumb = thumb.copy()
    if area is not None:
        x0, y0, x1, y1 = area
        _frame(thumb, (x0 // f, y0 // f, -(-x1 // f), -(-y1 // f)), FRAME)
    out = np.asarray(out_rgb, np.uint8)
    oh, ow = out.shape[:2]
    z = max(1, -(-OUT_MIN // max(oh, ow)))
    big = out[(np.arange(oh * z) // z)[:, None], np.arange(ow * z) // z]   # z 倍に拡大（np.repeat は使わない。32 ビット対策）
    sw = _swatches(palette)
    panels = [thumb, big, sw]
    height = max(p.shape[0] for p in panels) + 2 * MARGIN + 2
    width = sum(p.shape[1] for p in panels) + (len(panels) + 1) * MARGIN + 2
    img = np.empty((height, width, 3), np.uint8)
    img[:] = BACKGROUND
    x = MARGIN
    for i, p in enumerate(panels):
        ph, pw = p.shape[:2]
        if i == 1:   # 仕上がりのまわりに 1 画素の線（暗い絵でも背景との境が分かるように）
            img[MARGIN:MARGIN + ph + 2, x:x + pw + 2] = BORDER
            img[MARGIN + 1:MARGIN + 1 + ph, x + 1:x + 1 + pw] = p
            x += pw + 2 + MARGIN
        else:
            img[MARGIN:MARGIN + ph, x:x + pw] = p
            x += pw + MARGIN
    return img


# ---- 記録の文 ----

def _onoff(v) -> str:
    return "入" if v else "切"


def _value_text(item: str, v) -> str:
    """項目の値を、人が読める言葉にする。"""
    if v is None:
        return {"width": "（マス目を探す）", "canvas": "（足さない）", "aspect": "元のまま", "crop": "切り抜かない"}.get(item, "なし")
    if isinstance(v, bool):
        if item == "find_grid":
            return "マス目を探す" if v else "横のマス数で分ける"
        if item == "orient":
            return "直す" if v else "直さない"
        if item == "keep_darkest":
            return "取っておく" if v else "取っておかない"
        return _onoff(v)
    if item in ("max_size", "canvas"):
        return f"{v[0]}×{v[1]}"
    if item == "aspect":
        return f"{v[0]}:{v[1]}"
    if item == "anchor":
        return f"横 {v[0]}%・縦 {v[1]}%"
    if item == "crop":
        return f"X {v[0]}・Y {v[1]}・幅 {v[2]}・高さ {v[3]}"
    if item == "smooth":
        return SMOOTH_NAMES.get(v, str(v))
    if item == "dither":
        return "しない" if v == "off" else str(v)
    return str(v)


def _steps(info: dict) -> list[str]:
    """工程の順に、実際にしたこと（JSON の中身から）。"""
    s = info["settings"]
    steps = []
    photo = info.get("photo")
    if photo is not None and photo.get("orientation") not in (None, 1):
        steps.append(f"元の絵を読み込み、写真に記録された向き（EXIF の値 {photo['orientation']}）に回した")
    else:
        steps.append("元の絵を読み込んだ（透明な所は黒で埋めた）")
    if "crop" in info:
        r = info["crop"]["rect"]
        steps.append(f"四角く切り抜いた（X {r[0]}・Y {r[1]}・幅 {r[2]}・高さ {r[3]} 画素）")
    a = info.get("aspect")
    if a is not None and a["stage"] == "input":
        steps.append(f"比率 {a['ratio'][0]}:{a['ratio'][1]} に切り抜いた（切る位置 横 {a['anchor'][0]}%・縦 {a['anchor'][1]}%）")
    if photo is not None and photo.get("smooth"):
        sm = photo["smooth"]
        steps.append(f"色の塊をまとめた（強さ {SMOOTH_NAMES.get(sm['level'], sm['level'])}。"
                     f"桑原フィルタ 半径 {sm['radius']}・{sm['passes']} 回）")
    d = info["dots"]
    if d["method"] == "grid":
        steps.append(f"元の絵のマス目を探し、1 マスを 1 ドットにした（1 ドット {d['dot_size']:.1f} 画素 → "
                     f"{d['cells'][0]}×{d['cells'][1]} ドット）")
    else:
        steps.append(f"横 {d['width']} マスに分け、1 マスを 1 ドットにした（1 マス {d['cell_size'][0]:.1f}×"
                     f"{d['cell_size'][1]:.1f} 画素 → {d['cells'][0]}×{d['cells'][1]} ドット）")
    if a is not None and a["stage"] == "cells":
        steps.append(f"比率 {a['ratio'][0]}:{a['ratio'][1]} にマス単位で切り抜いた")
    c = info["colors"]
    if s.get("palette"):
        steps.append(f"読み込んだパレット（{len(s['palette'])} 色）のいちばん近い色に置き換えた")
    else:
        how = f"{c['limit']} 色以下に減らした"
        if s.get("four_bit"):
            how += "（各色を 4096 色に丸めた）"
        if c.get("darkest_kept"):
            how += f"。いちばん暗い色 {c['darkest_kept']} は残した"
        steps.append(how)
    if "similar" in info:
        steps.append(f"見た目でほぼ同じ色を {info['similar']['merged']} 組まとめた")
    if "dither" in info:
        steps.append(f"なめらかな所に {info['dither']['kind']} の網目を入れた（{info['dither']['changed']} ドット）")
    if "tidy_dots" in info:
        steps.append(f"孤立したドットを、まわりの色にそろえた（{info['tidy_dots']['changed']} ドット）")
    if "pattern" in info:
        t = info["pattern"]
        steps.append(f"ざらついた範囲を 2 色の模様に整えた（{t['regions']} か所・{t['changed']} ドット）")
    if "outline" in info:
        steps.append(f"輪郭の線を引いた（{info['outline']['drawn']} ドット）")
    if info.get("canvas"):
        cv = info["canvas"]
        steps.append(f"まわりに余白を足して {cv['width']}×{cv['height']} にした（余白の色 {cv['fill']['hex']}）")
    steps.append(f"{info['width']}×{info['height']} ドット・{c['used']} 色のインデックスカラーの PNG にした")
    return steps


def record_text(info: dict, source_bytes: bytes, png_bytes: bytes, out_name: str = "",
                palette_name: str = "") -> str:
    """記録の文（UTF-8 で書く .txt の中身。改行は LF）。info は変換の JSON の中身（`convert.result_info()`）。"""
    from .convert import ITEMS, MODES
    s = info["settings"]
    preset = info.get("preset")
    lines = ["作り方の記録（Still App）", "",
             "この絵は、下の「元の絵」から、Still App の決まった計算（下の設定と工程）で作りました。",
             "Still App の変換は生成 AI を使いません。同じ元の絵と同じ設定からは、いつでも同じ絵ができます。",
             "元の絵を自分でどう用意したか（自分で撮った写真・自分で描いた絵など）は、下の欄に書き足してください。",
             "",
             "■ 元の絵",
             f"  ファイル: {info.get('source') or '（名前なし）'}",
             f"  大きさ: {info['input']['width']}×{info['input']['height']} 画素",
             f"  指紋（SHA-256）: {hashlib.sha256(bytes(source_bytes)).hexdigest()}",
             "  用意のしかた: ",
             "",
             "■ 仕上がり",
             *([f"  ファイル: {out_name}"] if out_name else []),
             f"  大きさ: {info['width']}×{info['height']} ドット（絵の部分 {info['picture']['width']}×{info['picture']['height']}）",
             f"  色数: {info['colors']['used']} 色",
             f"  指紋（SHA-256）: {hashlib.sha256(bytes(png_bytes)).hexdigest()}",
             "",
             "■ 設定",
             f"  初めの設定: {MODES[s['mode']]['label']}"]
    if preset is None:
        lines.append("  変えた項目: なし（初めの設定のまま）")
        values = {k: MODES[s["mode"]][k] for k in ITEMS}
    else:
        lines.append("  変えた項目:")
        for k, ch in preset["changed"].items():
            lines.append(f"    {ITEM_NAMES.get(k, k)}: {_value_text(k, ch['preset'])} → {_value_text(k, ch['used'])}")
        values = {k: preset["values"].get(k) for k in ITEMS}
    lines.append("  項目の値（工程の順）:")
    for k in ITEMS:
        if k in ("anchor",) and values.get("aspect") is None:
            continue
        v = values.get(k)
        if k == "width" and v is None and values.get("find_grid") is False:
            v = info["dots"].get("width")
        lines.append(f"    {ITEM_NAMES.get(k, k)}: {_value_text(k, v)}")
    if s.get("palette"):
        lines.append(f"  読み込んだパレット: {palette_name or '（名前なし）'}（{len(s['palette'])} 色。ファイルの順のまま使った）")
    lines += ["", "■ 工程（した順）"]
    lines += [f"  {i}. {t}" for i, t in enumerate(_steps(info), 1)]
    lines += ["", "■ パレット（PNG の番号の順。使ったドット数）"]
    for p in info["palette"]:
        lines.append(f"  {p['index']:>3}  {p['hex']}  {p['count']}")
    if info.get("warnings"):
        lines += ["", "■ 警告"]
        lines += [f"  ・{w}" for w in info["warnings"]]
    lines += ["", "■ 記録の絵（同じ名前の _record.png）",
              "  左から、元の絵（縮めたもの。赤い枠は絵にした範囲）・仕上がり（拡大）・パレットの色見本です。",
              "",
              f"記録の形の版: {RECORD_VERSION}（作ったアプリ: Still App。設定の全部は同じ名前の .json にあります）"]
    return "\n".join(lines) + "\n"


def make_record(data: bytes, out: dict, out_name: str = "", palette_name: str = "") -> dict:
    """変換の結果（`convert.convert_still_bytes()` の戻り値）から、記録の絵と文を作る。

    戻り値: {"png": bytes, "text": str}
    """
    res, info = out["result"], out["info"]
    src = source_rgb(data, bool(res.settings.orient))
    area = info["dots"]["area"]
    png = encode_rgb_png(record_image(src, res.rgb(), res.palette, area))
    text = record_text(info, data, out["png"], out_name, palette_name)
    return {"png": png, "text": text}


def record_names(stem: str) -> tuple[str, str]:
    """記録のファイルの名前（絵・文）。stem は仕上がりの PNG の名前から .png を除いたもの。"""
    return f"{stem}_record.png", f"{stem}_record.txt"
