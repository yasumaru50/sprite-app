"""Pattern App の CLI。

    python -m apps.pattern list                                   # 文様と配色の一覧
    python -m apps.pattern seigaiha                               # → out/pattern/seigaiha.svg ほか
    python -m apps.pattern asanoha --preset shu --out out/pattern/麻の葉_朱
    python -m apps.pattern all --out out/pattern/                 # 全部の文様（フォルダに文様の名前で書く）
    python -m apps.pattern shippo --colors "#203040,#e0d0a0" --pixel-sizes 16,32
    python -m apps.pattern meander --palette out/still/部屋.gpl --pick 0,5   # Still で保存したパレットの色を使う

出力（<出力名> は --out。既定 out/pattern/<文様>）:
    <出力名>.svg（1 枚のタイル。つなぎ目なし）・<出力名>_sheet.svg（4 × 4 に並べた見本）・<出力名>.png（高解像度のタイル）・
    <出力名>_16.png ほか（ドット絵のタイル。インデックスカラー）・<出力名>_sample.png（並べた見本）・
    <出力名>.json（名前・意味・元の資料・設定）・<出力名>_description.md（説明文の下書き）
処理は retrocore.pattern。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from retrocore.pattern import catalog
from retrocore.pattern.convert import (COLOR_PRESETS, DEFAULT_PNG_WIDTH, DEFAULT_PRESET, DEFAULT_SIZE, PatternError,
                                       PatternSettings, make_pattern)
from retrocore.pattern.motifs import MOTIFS
from retrocore.sprite.palette import PaletteError, load_palette


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m apps.pattern",
                                description="伝統文様をプログラムで描き、つなぎ目のない SVG・PNG とドット絵のタイルを出す")
    p.add_argument("motif", help=f"文様（{' / '.join(MOTIFS)}）。all で全部、list で一覧")
    p.add_argument("--out", "-o", default=None,
                   help="出力名（拡張子なし）。all のときはフォルダ。既定 out/pattern/<文様>")
    p.add_argument("--size", type=int, default=DEFAULT_SIZE, help=f"SVG のタイルの幅（px）。既定 {DEFAULT_SIZE}")
    p.add_argument("--png-width", type=int, default=DEFAULT_PNG_WIDTH,
                   help=f"高解像度の PNG のタイルの幅（画素）。既定 {DEFAULT_PNG_WIDTH}")
    p.add_argument("--line", type=float, default=None,
                   help="ベクターの線の太さ（タイルの幅に対する %%。青海波・麻の葉・亀甲・籠目・菱だけ）。既定は文様ごと")
    p.add_argument("--density", type=int, default=None,
                   help="密度（青海波は 1 つの円の輪の数、ほかは 1 つのタイルに何回くり返すか）。"
                        "書かないときはベクターは文様の既定、ドット絵は大きさごとの既定")
    p.add_argument("--dot-line", type=int, default=1, help="ドット絵の線の太さ（ドット。青海波だけ）。既定 1")
    p.add_argument("--pixel-sizes", default="16,32,48",
                   help="ドット絵のタイルの大きさ（px。カンマ区切り）。既定 16,32,48。文様ごとに割り切れる数が要る")
    g = p.add_argument_group("色（地と柄の 2 色。どれか 1 つ）")
    g.add_argument("--preset", choices=list(COLOR_PRESETS), default=DEFAULT_PRESET,
                   help="名前の付いた配色。" + "・".join(f"{k} {v[2]}" for k, v in COLOR_PRESETS.items())
                        + f"。既定 {DEFAULT_PRESET}")
    g.add_argument("--colors", default=None, metavar="地,柄", help='色を 2 つ直接。例 "#1f3a5f,#f4efe4"')
    g.add_argument("--palette", type=Path, default=None,
                   help="パレットのファイル（.gpl・.hex・.png。Still・Sprite の --save-palette で保存した物）")
    g.add_argument("--pick", default=None, metavar="地,柄",
                   help="パレットの何番目の色を使うか（0 から）。既定はいちばん暗い色を地、いちばん明るい色を柄")
    return p


def _ints(text: str, what: str) -> tuple[int, ...]:
    try:
        return tuple(int(v) for v in text.split(",") if v.strip())
    except ValueError:
        raise PatternError(f"{what}は整数をカンマで区切って書いてください（{text!r}）") from None


def print_list():
    cat = catalog.load_catalog()
    print("文様:")
    for k, m in MOTIFS.items():
        print(f"  {k:10s} {cat[k]['name']}（{cat[k]['region']}）  密度: {m.density_help}")
    print("配色（--preset）:")
    for k, (bg, fg, label) in COLOR_PRESETS.items():
        print(f"  {k:10s} {label}  地 {bg}・柄 {fg}")


def run_one(key: str, args, out: Path) -> int:
    settings = PatternSettings(motif=key, size=args.size, line=args.line, density=args.density, dot_line=args.dot_line,
                               pixel_sizes=_ints(args.pixel_sizes, "--pixel-sizes"), png_width=args.png_width,
                               preset=args.preset)
    if args.colors:
        parts = [c for c in args.colors.split(",") if c.strip()]
        if len(parts) != 2:
            raise PatternError("--colors は 地,柄 の 2 色を書いてください")
        settings.colors = (parts[0], parts[1])
    if args.palette is not None:
        try:
            settings.palette = load_palette(args.palette)
        except (PaletteError, OSError) as e:
            raise PatternError(f"パレットを読めません: {e}") from None
        settings.palette_name = args.palette.name
        if args.pick:
            pick = _ints(args.pick, "--pick")
            if len(pick) != 2:
                raise PatternError("--pick は 地,柄 の 2 つの番号を書いてください")
            settings.pick = pick
    elif args.pick:
        raise PatternError("--pick は --palette と一緒に使います")
    res = make_pattern(settings, out.name)
    for w in res.warnings:
        print(f"警告: {w}", file=sys.stderr)
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix, data in res.files.items():
        (out.parent / (out.name + suffix)).write_bytes(data)
    print(f"{res.info['name']}: {out}.svg ほか {len(res.files)} ファイル（地 {res.info['colors']['ground']}・"
          f"柄 {res.info['colors']['figure']}）")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.motif == "list":
            print_list()
            return 0
        if args.motif == "all":
            folder = Path(args.out) if args.out else Path("out/pattern")
            for key in MOTIFS:
                run_one(key, args, folder / key)
            return 0
        if args.motif not in MOTIFS:
            raise PatternError(f"知らない文様です: {args.motif}（{', '.join(MOTIFS)}・all・list から選ぶ）")
        run_one(args.motif, args, Path(args.out) if args.out else Path("out/pattern") / args.motif)
        return 0
    except PatternError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
