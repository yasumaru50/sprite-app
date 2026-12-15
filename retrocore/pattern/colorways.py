"""1 つの文様を、配色（地と柄の 2 色の組）を変えてまとめて出す（色違いのまとめ売り・デジタルペーパー用）。

    from retrocore.pattern.colorways import select_colorways, make_colorway_pack
    pack = make_colorway_pack(PatternSettings("seigaiha"), select_colorways("wa"))
    # pack.files: {"svg/01_ai.svg": ..., "paper/01_ai.png": ..., "preview.png": ..., "colorways.json": ..., ...}

**配色の一覧**: `colorways.json`（キー → 地・柄・日本語と英語の名前・組（`wa` 和の色・`modern` 今風の色））。
最初の 5 つは `--preset` と同じ色。選び方は `all`・組の名前・キーをカンマで並べた物（`select_colorways()`）。
自分の配色はテキストのファイルに 1 行 1 組で `地,柄[,名前]`（注記は `//` から後ろ）（`parse_colorway_text()`）。
`swapped=True` で、地と柄を入れ替えた物も足す（キーの後ろに `_r`）。

**まとめのフォルダ**（中の名前は `NN_キー`。NN は 01 からの番号で、見本の画像の番号と同じ）:
- `svg/`: つなぎ目のない SVG のタイル　・`png/`: 高解像度の PNG のタイル　・`pixel/16/` ほか: ドット絵のタイル
- `paper/`: デジタルペーパー（タイルを並べた正方形の 1 枚。既定 3600 × 3600 画素 = 12 インチ・300 dpi。PNG（既定。2 色の絵なので JPG より小さい）か JPG）
- `preview.png`: 全部の配色を番号付きで並べた見本（出品の 1 枚目の画像の下書き）
- `colorways.json`: 文様の名前・意味・設定と、番号ごとの配色とファイル　・`description.md`: まとめ売りの説明文の下書き
- `texture/<大きさ>/`（`PatternSettings.textures` を書いたとき）: 3D 用の生地のテクスチャ。配色ごとの色の PNG（`NN_キー.png`）と、
  全部の配色で共通の `normal.png`（ノーマルマップ）・`height.png`（ハイトマップ）。`texture_preview.png` は 1 番目の配色を
  光を当てた板に貼った見本（`texture.py`）
- `liltoon/<文様>_liltoon.unitypackage`（`liltoon=True`。テクスチャが要る）: VRChat の lilToon の設定済みマテリアル集。
  配色ごとのマテリアルと、2 色を変えられる色替え用のマテリアル。いちばん大きいテクスチャを使う（`unity.py`）

1 つの配色の絵は、`make_pattern()` に色を 2 つ直接渡して作った物と同じ（SVG・PNG・ドット絵はバイト単位で同じ）。
地と柄の明るさの差が小さい配色（WCAG のコントラスト比が `LOW_CONTRAST` 未満）は、作るが警告する。
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from . import catalog, render
from .convert import PatternError, PatternSettings, hex_color, make_pattern, parse_color

COLORWAYS_PATH = Path(__file__).with_name("colorways.json")
SETS = {"wa": "和の色", "modern": "今風の色"}
LOW_CONTRAST = 2.0
MAX_COLORWAYS = 99
DEFAULT_PAPER = 3600          # デジタルペーパーの一辺（画素）。12 インチ・300 dpi
DEFAULT_PAPER_REPEAT = 4      # デジタルペーパーの横に、タイルを何回並べるか
MAX_PAPER = 8000
PAPER_FORMATS = ("png", "jpg")
JPEG_QUALITY = 90
ZIP_DATE_TIME = (1980, 1, 1, 0, 0, 0)


@dataclass(frozen=True)
class Colorway:
    key: str                         # ファイル名に使う（英数字と _）
    ground: tuple[int, int, int]
    figure: tuple[int, int, int]
    name: str = ""
    name_en: str = ""


def load_colorways() -> dict[str, dict]:
    data = json.loads(COLORWAYS_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _from_entry(key: str, v: dict) -> Colorway:
    return Colorway(key, parse_color(v["ground"]), parse_color(v["figure"]), v["name"], v["name_en"])


def select_colorways(spec: str = "all") -> list[Colorway]:
    """`all`・組の名前（`wa`・`modern`）・キー（カンマ区切り。組の名前と混ぜてもよい）から配色を選ぶ。並びは一覧の順。"""
    table = load_colorways()
    keys: list[str] = []
    for part in (p.strip() for p in spec.split(",")):
        if not part:
            continue
        if part == "all":
            add = list(table)
        elif part in SETS:
            add = [k for k, v in table.items() if v["set"] == part]
        elif part in table:
            add = [part]
        else:
            raise PatternError(f"知らない配色です: {part}（all・{'・'.join(SETS)}・{', '.join(table)} から選ぶ）")
        keys += [k for k in add if k not in keys]
    if not keys:
        raise PatternError("配色を 1 つ以上選んでください")
    return [_from_entry(k, table[k]) for k in keys]


def parse_colorway_text(text: str) -> list[Colorway]:
    """自分の配色のファイル（1 行 1 組で `地,柄[,名前]`）。`//` から後ろと空の行は読まない（色の # と分けるため、注記は //）。
    キーは c01・c02 …。"""
    out = []
    for no, raw in enumerate(text.splitlines(), 1):
        line = raw.split("//", 1)[0].strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2 or len(parts) > 3:
            raise PatternError(f"配色のファイルの {no} 行目は 地,柄[,名前] の形で書いてください（{raw!r}）")
        name = parts[2] if len(parts) == 3 else ""
        out.append(Colorway(f"c{len(out) + 1:02d}", parse_color(parts[0]), parse_color(parts[1]), name, name))
    if not out:
        raise PatternError("配色のファイルに配色がありません")
    return out


def with_swapped(colorways: list[Colorway]) -> list[Colorway]:
    """それぞれの配色の後ろに、地と柄を入れ替えた物を足す（キーの後ろに _r）。"""
    out = []
    for c in colorways:
        out.append(c)
        out.append(Colorway(c.key + "_r", c.figure, c.ground, c.name + "（入れ替え）" if c.name else "",
                            c.name_en + " (reversed)" if c.name_en else ""))
    return out


def contrast_ratio(a, b) -> float:
    """WCAG のコントラスト比（1〜21）。"""
    def lum(c):
        v = np.asarray(c, dtype=np.float64) / 255
        v = np.where(v <= 0.03928, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
        return float(v @ np.array([0.2126, 0.7152, 0.0722]))
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# ---- デジタルペーパー ----

def paper_image(vec, colors, paper: int, repeat: int) -> np.ndarray:
    """タイルを横に repeat 回並べた、paper × paper 画素の 1 枚（RGB）。タイルを paper / repeat 画素の幅で描いて並べ、
    はみ出した所を切る（縦横の比が無理数の文様は下の端でちょうど切れないので、上下に並べるとつなぎ目が出ることがある）。"""
    width, height, prims = vec
    tw = paper // repeat
    tile = render.raster_tile(width, height, prims, colors, tw)
    ny = -(-paper // tile.shape[0])
    big = np.tile(tile, (ny, repeat + 1, 1))
    return np.ascontiguousarray(big[:paper, :paper])


def encode_paper(arr: np.ndarray, fmt: str) -> bytes:
    buf = io.BytesIO()
    img = Image.fromarray(arr)
    if fmt == "jpg":
        img.save(buf, format="JPEG", quality=JPEG_QUALITY, subsampling=0, dpi=(300, 300))
    else:
        img.save(buf, format="PNG", optimize=False, dpi=(300, 300))
    return buf.getvalue()


# ---- 見本の画像 ----

# 3 × 5 の数字（見本の画像の番号。フォントのファイルを使わず、どこで作っても同じ絵にする）
_DIGITS = {
    "0": "111101101101111", "1": "010110010010111", "2": "111001111100111", "3": "111001111001111",
    "4": "101101111001001", "5": "111100111001111", "6": "111100111101111", "7": "111001001001001",
    "8": "111101111101111", "9": "111101111001111",
}
THUMB = 180
LABEL_H = 28
PREVIEW_GAP = 10
PREVIEW_COLS = 6


def _draw_number(out: np.ndarray, x: int, y: int, text: str, scale: int, color) -> None:
    for ch in text:
        bits = np.array([int(b) for b in _DIGITS[ch]], dtype=bool).reshape(5, 3)
        glyph = np.repeat(np.repeat(bits, scale, axis=0), scale, axis=1)
        region = out[y:y + glyph.shape[0], x:x + glyph.shape[1]]
        region[glyph] = color
        x += 4 * scale


def preview_sheet(thumbs: list[np.ndarray], colorways: list[Colorway], cols: int = PREVIEW_COLS) -> np.ndarray:
    """全部の配色を並べた見本（RGB）。1 マスは高解像度のタイルを 2 × 2 に並べて縮めた物と、下に番号と 2 色の見本。"""
    n = len(thumbs)
    cols = max(1, min(cols, n))
    rows = -(-n // cols)
    cell_w, cell_h = THUMB, THUMB + LABEL_H
    W = cols * cell_w + (cols + 1) * PREVIEW_GAP
    H = rows * cell_h + (rows + 1) * PREVIEW_GAP
    out = np.full((H, W, 3), 255, np.uint8)
    for i, (t, c) in enumerate(zip(thumbs, colorways)):
        x = PREVIEW_GAP + (i % cols) * (cell_w + PREVIEW_GAP)
        y = PREVIEW_GAP + (i // cols) * (cell_h + PREVIEW_GAP)
        out[y:y + THUMB, x:x + THUMB] = t
        _draw_number(out, x + 2, y + THUMB + 6, f"{i + 1:02d}", 3, (60, 60, 60))
        for j, col in enumerate((c.ground, c.figure)):      # 右下に地と柄の色の四角
            sx = x + THUMB - 2 * 22 + j * 22
            out[y + THUMB + 5:y + THUMB + 23, sx:sx + 18] = (160, 160, 160)
            out[y + THUMB + 6:y + THUMB + 22, sx + 1:sx + 17] = col
    return out


def _thumb(hires: np.ndarray) -> np.ndarray:
    big = np.tile(hires, (2, 2, 1))
    side = min(big.shape[:2])
    big = big[:side, :side]              # 縦が短い文様（麻の葉など）は正方形に切る
    return np.asarray(Image.fromarray(big).resize((THUMB, THUMB), Image.LANCZOS), dtype=np.uint8)


# ---- まとめ ----

@dataclass
class ColorwayPack:
    files: dict[str, bytes]               # フォルダの中の名前（/ 区切り）→ 中身
    info: dict
    warnings: list[str] = field(default_factory=list)


def _describe_pack(info: dict, motif: str) -> str:
    m = catalog.load_catalog()[motif]
    cws = info["colorways"]
    n = len(cws)
    paper = info["settings"].get("paper")
    px = info["tile"]["pixel"]
    lines = [f"# {m['name_en']} — {n} colorways / {m['name']}・{n} 色", "", "## English (draft)", "",
             f"A traditional pattern in {n} colorways, drawn as clean, seamless vector art.", "", m["meaning_en"], "",
             "What you get:"]
    if paper:
        lines.append(f"- {n} digital papers, {paper['size']} x {paper['size']} px "
                     f"({paper['size'] / 300:g} x {paper['size'] / 300:g} in at 300 dpi), {paper['format'].upper()}")
    lines += [f"- {n} seamless SVG tiles (scale to any size) and {n} high-resolution PNG tiles"]
    if px:
        lines.append(f"- Pixel-art tiles at {', '.join(f'{s}x{s}' for s, _ in px)} px in every colorway, drawn dot by dot (not resized)")
    tex = info["settings"].get("texture")
    lil = info["settings"].get("liltoon")
    if tex:
        sizes = " and ".join(f"{z}x{z}" for z in tex["sizes"])
        lines.append(f"- Seamless 3D fabric textures for VRChat / lilToon, Unity and Blender: {n} color maps at {sizes} px, "
                     f"plus a matching normal map ({'DirectX' if tex['normal'] == 'directx' else 'OpenGL'}) and height map")
    if lil:
        lines.append(f"- A ready-to-use lilToon material pack (.unitypackage): {n} materials, one per colorway, plus a recolor "
                     f"material where you pick any two colors (textures at {lil['size']} px)")
    lines += ["- Colorways:"] + [f"  {i + 1:02d}. {c['name_en'] or c['key']} ({c['ground']} / {c['figure']})" for i, c in enumerate(cws)]
    lines += ["", "Drawn with my own program (no generative AI). Proportions and colors are my own design.", "",
              "## 日本語（下書き）", "", f"{m['name']}（{m['reading']}）。{m['region']}の文様を {n} 通りの配色で。", "", m["meaning"], ""]
    if paper:
        lines.append(f"- デジタルペーパー {n} 枚（{paper['size']} × {paper['size']} 画素。300 dpi で "
                     f"{paper['size'] / 300:g} インチ角・{paper['format'].upper()}）")
    lines.append(f"- つなぎ目のない SVG と高解像度の PNG のタイル（各 {n} 枚）")
    if px:
        lines.append(f"- ドット絵のタイル（{'・'.join(str(s) for s, _ in px)} px。縮めずにドット単位で描いた物。全部の配色）")
    if tex:
        lines.append(f"- 3D 用の生地テクスチャ（VRChat の lilToon・Unity・Blender）: 色 {n} 枚（{'・'.join(str(z) for z in tex['sizes'])} px）"
                     f"と、共通のノーマルマップ（{'DirectX' if tex['normal'] == 'directx' else 'OpenGL'} 形式）・ハイトマップ")
    if lil:
        lines.append(f"- lilToon の設定済みマテリアル（.unitypackage）: 配色ごとに {n} 個と、好きな 2 色に変えられる色替え用 1 個"
                     f"（テクスチャ {lil['size']} px）")
    lines += ["- 配色:"] + [f"  {i + 1:02d}. {c['name'] or c['key']}（{c['ground']}・{c['figure']}）" for i, c in enumerate(cws)]
    lines += [f"- 作図: {m['design_note']}", "", "## 元の資料", ""]
    for s in m["sources"]:
        mark = "" if s.get("checked") else "（要確認）"
        lines.append(f"- {s['title']}・{s['rights']}{mark}" + (f" — {s['note']}" if s.get("note") and not s.get("checked") else ""))
    lines += ["", "## フォルダ", "", "- `preview.png`: 全部の配色の見本（番号は下の配色の番号）",
              "- `svg/`・`png/`: タイル" + ("・`paper/`: デジタルペーパー" if paper else "")
              + ("・`pixel/<大きさ>/`: ドット絵のタイル" if px else ""), "- `colorways.json`: 番号ごとの配色と設定"]
    if tex:
        lines += ["- `texture/<大きさ>/`: 生地のテクスチャ（`NN_キー.png` が色、`normal.png`・`height.png` は全部の配色で共通）。"
                  "`texture_preview.png` は 1 番目の配色を光を当てた板に貼った見本"]
    if lil:
        lines += [f"- `liltoon/`: lilToon のマテリアル集。Unity で読み込むと `{lil['root']}/` に入る"]
    lines.append("")
    return "\n".join(lines)


LILTOON_ROOT = "PatternMaterials"


def _unity_title(name_en: str, motif: str) -> str:
    """Unity のフォルダの名前（英数字だけ）。例 "Seigaiha (blue ocean waves)" → "Seigaiha"。"""
    word = name_en.split("(")[0].strip()
    word = "".join(ch for ch in word.title() if ch.isascii() and ch.isalnum())
    return word or motif


def _liltoon_readme(first_info: dict, entries: list[dict], size: int) -> str:
    n = len(entries)
    lines = [f"{first_info['name']}（{first_info['reading']}）lilToon マテリアル集 / {first_info['name_en']} lilToon materials", "",
             "【使い方】",
             "1. 先に lilToon（2.4.1 以降）をプロジェクトに入れておく（VCC の Manage Project から）",
             "2. この unitypackage を Unity の画面にドラッグして Import",
             "3. Materials フォルダのマテリアルを、服や小物のメッシュにドラッグ",
             "4. 柄の大きさは、マテリアルの「メイン」のテクスチャの Tiling（例 2, 2 で半分の大きさ）で変える",
             "",
             "【中身】",
             f"- *_01〜_{n:02d}: 配色ごとのマテリアル（色のテクスチャとノーマルマップ。{size} px・つなぎ目なし）",
             "- *_00_recolor: 色替え用。「メインカラー」の色が地、「メインカラー2nd」の色が柄。好きな 2 色にできる",
             "- 使う前にマテリアルを複製（Ctrl+D）しておくと、元に戻せます",
             "- 影・輪郭線などは lilToon の既定のままです。お好みで足してください",
             "",
             "[How to use]",
             "1. Install lilToon (2.4.1 or later) in your project first (VCC > Manage Project).",
             "2. Drag this unitypackage into Unity and click Import.",
             "3. Drag a material from the Materials folder onto your mesh.",
             "4. Change the pattern scale with the Main texture Tiling (e.g. 2, 2 makes it half the size).",
             f"- *_01 to _{n:02d}: one material per colorway (color map + normal map, {size} px, seamless).",
             "- *_00_recolor: pick any two colors. Main Color = ground, Main Color 2nd = pattern.",
             ""]
    return "\n".join(lines)


def make_colorway_pack(s: PatternSettings, colorways: list[Colorway], paper: int | None = DEFAULT_PAPER,
                       paper_repeat: int = DEFAULT_PAPER_REPEAT, paper_format: str = "png", liltoon: bool = False,
                       liltoon_root: str = LILTOON_ROOT) -> ColorwayPack:
    """1 つの文様を、配色ごとに作ってまとめる。paper が None か 0 ならデジタルペーパーを作らない。
    liltoon=True で lilToon のマテリアル集（.unitypackage）も作る（s.textures が要る）。"""
    if liltoon:
        if not s.textures:
            raise PatternError("lilToon のマテリアル集（--liltoon）には、生地のテクスチャ（--texture）が要ります")
        if s.normal_dx:
            raise PatternError("lilToon のマテリアル集（--liltoon）は OpenGL 形式のノーマルマップで作ります（--normal-dx を外す）")
        if not liltoon_root or not all(ch.isalnum() or ch in "_-" for ch in liltoon_root) or not liltoon_root.isascii():
            raise PatternError("--liltoon-folder は英数字と _ - だけで書いてください")
    if not colorways:
        raise PatternError("配色を 1 つ以上選んでください")
    if len(colorways) > MAX_COLORWAYS:
        raise PatternError(f"配色は {MAX_COLORWAYS} 組までです（{len(colorways)} 組）")
    keys = [c.key for c in colorways]
    if len(set(keys)) != len(keys):
        raise PatternError("同じ配色が 2 回あります")
    if paper:
        if not 256 <= paper <= MAX_PAPER:
            raise PatternError(f"--paper は 256〜{MAX_PAPER} にしてください（作らないときは 0）")
        if not 1 <= paper_repeat <= 32:
            raise PatternError("--paper-repeat は 1〜32 にしてください")
        if paper_format not in PAPER_FORMATS:
            raise PatternError(f"--paper-format は {'・'.join(PAPER_FORMATS)} から選んでください")
    files: dict[str, bytes] = {}
    thumbs, entries, warnings = [], [], []
    first_info = first_vector = None
    tex_info = tex_arrays = None
    for i, c in enumerate(colorways):
        if c.ground == c.figure:
            raise PatternError(f"配色 {c.key} は地と柄が同じ色です")
        stem = f"{i + 1:02d}_{c.key}"
        one = replace(s, colors=(hex_color(c.ground), hex_color(c.figure)), palette=None, pick=None, palette_name=None,
                      textures=())
        res = make_pattern(one, stem)
        if s.textures and tex_info is None:          # 形（ノーマル・ハイト）は配色によらないので 1 回だけ
            from .texture import TextureError, make_shape_maps
            try:
                shape_files, tex_info, tex_arrays = make_shape_maps(res.vector, s.textures, s.texture_repeat,
                                                                    s.normal_strength, s.normal_dx, s.sunken)
            except TextureError as e:
                raise PatternError(str(e)) from None
            files.update({f"texture/{k}": v for k, v in shape_files.items()})
        if first_info is None:
            first_info = res.info
            first_vector = res.vector
            warnings += res.warnings
        ratio = contrast_ratio(c.ground, c.figure)
        if ratio < LOW_CONTRAST:
            warnings.append(f"配色 {i + 1:02d}（{c.name or c.key}）は地と柄の明るさが近く、柄が見えにくいかもしれません"
                            f"（コントラスト比 {ratio:.2f}）")
        names = {"svg": f"svg/{stem}.svg", "png": f"png/{stem}.png"}
        files[names["svg"]] = res.files[".svg"]
        files[names["png"]] = res.files[".png"]
        for size in res.pixel_tiles:
            names[f"pixel_{size}"] = f"pixel/{size}/{stem}.png"
            files[names[f"pixel_{size}"]] = res.files[f"_{size}.png"]
        if paper:
            names["paper"] = f"paper/{stem}.{paper_format}"
            files[names["paper"]] = encode_paper(paper_image(res.vector, res.colors, paper, paper_repeat), paper_format)
        if tex_info is not None:
            from .texture import preview_image, texture_rgb
            nx, ny = tex_info["tiles"]
            for size in tex_info["sizes"]:
                rgb = texture_rgb(res.vector, res.colors, size, nx, ny)
                names[f"texture_{size}"] = f"texture/{size}/{stem}.png"
                files[names[f"texture_{size}"]] = render.encode_png(rgb)
                if i == 0 and size == tex_arrays["size"]:
                    files["texture_preview.png"] = render.encode_png(
                        preview_image(rgb, tex_arrays["normal"], tex_arrays["height"]))
        thumbs.append(_thumb(res.hires))
        entries.append({"no": i + 1, "key": c.key, "name": c.name, "name_en": c.name_en,
                        "ground": hex_color(c.ground), "figure": hex_color(c.figure),
                        "contrast": round(ratio, 2), "files": names})
    files["preview.png"] = render.encode_png(preview_sheet(thumbs, colorways))
    settings = {k: v for k, v in first_info["settings"].items() if k not in ("preset", "palette", "pick")}
    if paper:
        settings["paper"] = {"size": paper, "repeat": paper_repeat, "format": paper_format, "dpi": 300}
    if tex_info is not None:
        settings["texture"] = tex_info
    if liltoon:
        from .texture import mask_png
        from .unity import make_liltoon_package
        size = max(tex_info["sizes"])
        nx, ny = tex_info["tiles"]
        pkg, contents = make_liltoon_package(
            s.motif, _unity_title(first_info["name_en"], s.motif), entries,
            [files[e["files"][f"texture_{size}"]] for e in entries], files[f"texture/{size}/normal.png"],
            mask_png(first_vector, size, nx, ny), size, _liltoon_readme(first_info, entries, size), liltoon_root)
        files[f"liltoon/{s.motif}_liltoon.unitypackage"] = pkg
        settings["liltoon"] = {"size": size, "root": contents["root"], "materials": len(contents["materials"])}
    info = {"app": "pattern", "kind": "colorways", "version": 1}
    info.update({k: first_info[k] for k in ("motif", "name", "reading", "name_en", "region", "meaning", "meaning_en",
                                             "sources", "design_note", "tile")})
    info["settings"] = settings
    info["colorways"] = entries
    if warnings:
        info["warnings"] = warnings
    files["description.md"] = _describe_pack(info, s.motif).encode("utf-8")
    info["files"] = (["preview.png", "colorways.json", "description.md"]
                     + (["texture_preview.png"] if "texture_preview.png" in files else []) + [k for k in files if "/" in k])
    files["colorways.json"] = (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    return ColorwayPack(files, info, warnings)


def zip_pack(files: dict[str, bytes], top: str) -> bytes:
    """まとめのフォルダを 1 つの ZIP に（中は top/ の下。日時を固定し、圧縮しない = どこで作っても同じ ZIP）。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(f"{top}/{name}", ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, files[name])
    return buf.getvalue()
