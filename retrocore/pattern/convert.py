"""Pattern App の入口: 設定から、1 つの文様の出力（SVG・高解像度の PNG・ドット絵のタイル・並べた見本・JSON・説明文の下書き）を作る。

**色**: 地（番号 0）と柄（番号 1）の 2 色。次のどれかで決める。
- 名前の付いた配色（`COLOR_PRESETS`。自分で決めた組み合わせ。既定 `ai` 藍と生成り）
- 色を 2 つ直接（`colors=("#1f3a5f", "#f4efe4")`）
- パレットのファイル（Still App・Sprite App の `--save-palette` で保存した `.gpl`・`.hex`、見本の `.png`）から 2 つ選ぶ
  （`palette` と `pick`。pick を書かないときは、いちばん暗い色を地・いちばん明るい色を柄にする）

**密度**: 文様ごとの意味（青海波は 1 つの円の輪の数、ほかは 1 つのタイルに何回くり返すか）。書かないときは、ベクターは文様の既定、
ドット絵は大きさごとの既定（`pixel_density()`。16 px でも形が分かる数）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import catalog, render
from .motifs import MOTIFS, MotifError

COLOR_PRESETS: dict[str, tuple[str, str, str]] = {
    # 名前: (地, 柄, 説明)
    "ai": ("#1f3a5f", "#f4efe4", "藍と生成り"),
    "sumi": ("#222222", "#efefe8", "墨と白"),
    "shu": ("#f4efe4", "#b8352c", "生成りと朱"),
    "matsuba": ("#3f5f3a", "#e8e0c8", "松葉色と砂色"),
    "kin": ("#1a1a1a", "#c9a24a", "黒と金"),
}
DEFAULT_PRESET = "ai"
DEFAULT_PIXEL_SIZES = (16, 32, 48)
DEFAULT_SIZE = 512          # SVG のタイルの幅（px）
DEFAULT_PNG_WIDTH = 1024    # 高解像度の PNG のタイルの幅（画素）
MAX_PIXEL_SIZE = 256
MAX_PNG_WIDTH = 4096

# 青海波のドット絵の輪の数（大きさごと。16 px で 4 つの輪にすると線と線がくっつく）
SEIGAIHA_RINGS = {16: 2, 32: 3, 48: 4}


class PatternError(ValueError):
    """設定のまちがい（知らない文様・色の書き方・割り切れない大きさなど）。"""


def parse_color(text: str) -> tuple[int, int, int]:
    t = text.strip().lstrip("#")
    if len(t) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in t):
        raise PatternError(f"色は #RRGGBB の形で書いてください（{text!r}）")
    return tuple(int(t[i:i + 2], 16) for i in (0, 2, 4))


def hex_color(c) -> str:
    return "#%02x%02x%02x" % tuple(int(v) for v in c)


def pick_from_palette(palette: np.ndarray, pick: tuple[int, int] | None) -> tuple[tuple, tuple]:
    pal = np.asarray(palette, dtype=np.uint8).reshape(-1, 3)
    if len(pal) < 2:
        raise PatternError("パレットに色が 2 つ以上要ります")
    if pick is None:
        lum = pal.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
        order = np.argsort(lum, kind="stable")
        pick = (int(order[0]), int(order[-1]))
    for i in pick:
        if not 0 <= i < len(pal):
            raise PatternError(f"パレットの番号 {i} はありません（0〜{len(pal) - 1}）")
    if pick[0] == pick[1]:
        raise PatternError("地と柄に同じ番号は選べません")
    return tuple(int(v) for v in pal[pick[0]]), tuple(int(v) for v in pal[pick[1]])


def pixel_density(key: str, size: int, given: int | None) -> int:
    if given is not None:
        return given
    if key == "seigaiha":
        return SEIGAIHA_RINGS.get(size, max(2, min(5, size // 12)))
    return MOTIFS[key].default_density


@dataclass
class PatternSettings:
    motif: str
    size: int = DEFAULT_SIZE
    line: float | None = None             # ベクターの線の太さ（タイルの幅に対する %）。None は文様の既定
    density: int | None = None
    dot_line: int = 1                     # ドット絵の線の太さ（ドット。青海波だけ）
    pixel_sizes: tuple[int, ...] = DEFAULT_PIXEL_SIZES
    png_width: int = DEFAULT_PNG_WIDTH
    preset: str = DEFAULT_PRESET
    colors: tuple[str, str] | None = None
    palette: np.ndarray | None = field(default=None, repr=False)
    pick: tuple[int, int] | None = None
    palette_name: str | None = None       # JSON に書くパレットのファイル名
    stitch: object = None                 # クロスステッチのマス目（stitch.StitchSettings）。None は作らない
    textures: tuple[int, ...] = ()        # 3D 用の生地のテクスチャ（色・ノーマル・ハイト）の大きさ（画素）。空なら作らない
    texture_repeat: int = 1               # テクスチャの横にタイルを最低いくつ並べるか
    normal_strength: float = 1.0          # ノーマルマップの凹凸の強さ
    normal_dx: bool = False               # ノーマルマップを DirectX 形式に（既定は OpenGL 形式。Unity・lilToon）
    sunken: bool = False                  # ハイトマップで柄を低く（既定は柄を高く）

    def validate(self):
        if self.motif not in MOTIFS:
            raise PatternError(f"知らない文様です: {self.motif}（{', '.join(MOTIFS)} から選ぶ）")
        if self.size <= 0:
            raise PatternError("--size は 1 以上にしてください")
        if not 16 <= self.png_width <= MAX_PNG_WIDTH:
            raise PatternError(f"--png-width は 16〜{MAX_PNG_WIDTH} にしてください")
        if self.density is not None and not 1 <= self.density <= 12:
            raise PatternError("--density は 1〜12 にしてください")
        if self.line is not None and not 0 < self.line < 25:
            raise PatternError("--line は 0 より大きく 25 より小さい数（タイルの幅に対する %）にしてください")
        if not 1 <= self.dot_line <= 8:
            raise PatternError("--dot-line は 1〜8 にしてください")
        for s in self.pixel_sizes:
            if not 1 <= s <= MAX_PIXEL_SIZE:
                raise PatternError(f"ドット絵の大きさは 1〜{MAX_PIXEL_SIZE} にしてください（{s}）")
        if self.preset not in COLOR_PRESETS:
            raise PatternError(f"知らない配色です: {self.preset}（{', '.join(COLOR_PRESETS)} から選ぶ）")
        if self.colors is not None and self.palette is not None:
            raise PatternError("色の直接の指定と、パレットのファイルは一緒に使えません")
        if self.stitch is not None:
            self.stitch.validate()
        if self.textures:
            from .texture import MAX_REPEAT, TextureError, validate_sizes
            try:
                validate_sizes(self.textures)
            except TextureError as e:
                raise PatternError(str(e)) from None
            if not 1 <= self.texture_repeat <= MAX_REPEAT:
                raise PatternError(f"--texture-repeat は 1〜{MAX_REPEAT} にしてください")
            if not 0 < self.normal_strength <= 10:
                raise PatternError("--normal-strength は 0 より大きく 10 以下にしてください")

    def resolve_colors(self) -> tuple[tuple, tuple]:
        if self.palette is not None:
            return pick_from_palette(self.palette, self.pick)
        if self.colors is not None:
            bg, fg = (parse_color(c) for c in self.colors)
        else:
            bg, fg = (parse_color(c) for c in COLOR_PRESETS[self.preset][:2])
        if bg == fg:
            raise PatternError("地と柄が同じ色です")
        return bg, fg


@dataclass
class PatternResult:
    files: dict[str, bytes]                # 出力名の後ろに付ける名前（例 "_16.png"）→ 中身
    pixel_tiles: dict[int, np.ndarray]     # 大きさ → 番号の配列
    vector: tuple[float, float, list]
    hires: np.ndarray
    colors: tuple[tuple, tuple]
    info: dict
    warnings: list[str] = field(default_factory=list)


def make_pattern(s: PatternSettings, out_name: str = "pattern") -> PatternResult:
    """1 つの文様の出力をまとめて作る。files のキーは out_name に付ける後ろの部分（".svg"・"_16.png" など）。"""
    s.validate()
    motif = MOTIFS[s.motif]
    colors = s.resolve_colors()
    meta = catalog.load_catalog()[s.motif]
    density = s.density if s.density is not None else motif.default_density
    line_pct = s.line if s.line is not None else motif.default_line
    line = (line_pct or 0) * s.size / 100
    try:
        vec = motif.vector(float(s.size), line, density)
        pixel_tiles = {}
        pixel_density_used = {}
        warnings = []
        for size in s.pixel_sizes:
            d = pixel_density(s.motif, size, s.density)
            small = size < motif.min_pixel
            if not (small and size in DEFAULT_PIXEL_SIZES):  # 既定の大きさが小さすぎるときは、割り切れなくても止めずに警告だけ
                tile = motif.pixel(size, s.dot_line, d)     # 割り切れない大きさはここで止まる
            if small:
                warnings.append(f"{meta['name']}の {size} px のドット絵は、線が混み合って形が残らないので作りませんでした"
                                f"（{motif.min_pixel} px から）")
                continue
            pixel_tiles[size] = tile
            pixel_density_used[size] = d
    except MotifError as e:
        raise PatternError(str(e)) from None
    width, height, prims = vec
    title = f"{meta['name']} {meta['name_en']}"
    hires = render.raster_tile(width, height, prims, colors, s.png_width)
    files: dict[str, bytes] = {
        ".svg": render.svg_tile(width, height, prims, colors, title).encode("utf-8"),
        "_sheet.svg": render.svg_sheet(width, height, prims, colors, title=title, pattern_id=f"{s.motif}-tile").encode("utf-8"),
        ".png": render.encode_png(hires),
    }
    for size, idx in pixel_tiles.items():
        files[f"_{size}.png"] = render.indexed_png(idx, colors)
    files["_sample.png"] = render.encode_png(render.sample_sheet(pixel_tiles, hires, colors))
    stitch_info = None
    if s.stitch is not None:
        from .stitch import make_stitch
        stitch_files, stitch_info, stitch_warnings = make_stitch(s.motif, meta["name"], s.stitch, colors, s.dot_line,
                                                                 s.density, out_name)
        files.update(stitch_files)
        warnings += stitch_warnings
    texture_info = None
    if s.textures:
        from .texture import make_textures
        tex_files, texture_info = make_textures(vec, colors, s.textures, s.texture_repeat, s.normal_strength,
                                                s.normal_dx, s.sunken)
        for k, data in tex_files.items():           # "1024/color.png" → "_tex1024_color.png"・"preview.png" → "_tex_preview.png"
            files["_tex" + k.replace("/", "_") if "/" in k else "_tex_" + k] = data
    names = [out_name + k for k in files] + [out_name + ".json", out_name + "_description.md"]
    colors_hex = [hex_color(c) for c in colors]
    settings = {"motif": s.motif, "size": s.size, "density": density, "line": line_pct, "dot_line": s.dot_line,
                "pixel_sizes": list(s.pixel_sizes), "pixel_density": {str(k): v for k, v in pixel_density_used.items()},
                "png_width": s.png_width}
    if s.palette is not None:
        settings["palette"] = s.palette_name
        settings["pick"] = list(s.pick) if s.pick else None
    elif s.colors is None:
        settings["preset"] = s.preset
    info = {
        "app": "pattern", "version": 1, "motif": s.motif,
        "name": meta["name"], "reading": meta["reading"], "name_en": meta["name_en"], "region": meta["region"],
        "meaning": meta["meaning"], "meaning_en": meta["meaning_en"], "sources": meta["sources"],
        "design_note": meta["design_note"],
        "colors": {"ground": colors_hex[0], "figure": colors_hex[1]},
        "tile": {"svg": [round(width, 3), round(height, 3)], "png": list(render.raster_size(width, height, s.png_width)),
                 "pixel": [[k, k] for k in pixel_tiles]},
        "settings": settings, "files": names,
    }
    if stitch_info is not None:
        info["stitch"] = {"stitches": stitch_info["stitches"], "isolated": stitch_info["isolated"]["count"],
                          "total": stitch_info["stitch"]["total"]}
        if "pdf" in stitch_info:
            info["stitch"]["pdf"] = {"pages": stitch_info["pdf"]["pages"], "paper": stitch_info["pdf"]["paper"]}
        if "stitched" in stitch_info:
            info["stitch"]["stitched"] = {k: stitch_info["stitched"][k] for k in ("frames", "size", "cell_px")}
        if "beads" in stitch_info:
            info["stitch"]["beads"] = {k: stitch_info["beads"][k]["beads"] for k in stitch_info["beads"]["kinds"]}
        if "set" in stitch_info:
            ss = stitch_info["set"]
            info["stitch"]["set"] = {"name": ss["name"], "count": ss["count"], "pages": ss["pdf"]["pages"],
                                     "paper": ss["pdf"]["paper"], "cover": ss["cover"]["size"]}
    if texture_info is not None:
        info["texture"] = texture_info
    if warnings:
        info["warnings"] = warnings
    files[".json"] = (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    files["_description.md"] = catalog.describe(s.motif, info, names, colors_hex, list(pixel_tiles)).encode("utf-8")
    return PatternResult(files, pixel_tiles, vec, hires, colors, info, warnings)
