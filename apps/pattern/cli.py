"""Pattern App の CLI。

    python -m apps.pattern list                                   # 文様と配色の一覧
    python -m apps.pattern seigaiha                               # → out/pattern/seigaiha.svg ほか
    python -m apps.pattern asanoha --preset shu --out out/pattern/麻の葉_朱
    python -m apps.pattern all --out out/pattern/                 # 全部の文様（フォルダに文様の名前で書く）
    python -m apps.pattern shippo --colors "#203040,#e0d0a0" --pixel-sizes 16,32
    python -m apps.pattern meander --palette out/still/部屋.gpl --pick 0,5   # Still で保存したパレットの色を使う
    python -m apps.pattern seigaiha --colorways all --zip         # 色違いをまとめて（→ out/pattern/seigaiha_colorways/）
    python -m apps.pattern asanoha --colorways wa --swap --out out/pattern/麻の葉_和の色
    python -m apps.pattern shippo --colorways-file 配色.txt --paper 0

出力（<出力名> は --out。既定 out/pattern/<文様>）:
    <出力名>.svg（1 枚のタイル。つなぎ目なし）・<出力名>_sheet.svg（4 × 4 に並べた見本）・<出力名>.png（高解像度のタイル）・
    <出力名>_16.png ほか（ドット絵のタイル。インデックスカラー）・<出力名>_sample.png（並べた見本）・
    <出力名>.json（名前・意味・元の資料・設定）・<出力名>_description.md（説明文の下書き）
色違いのまとめ（--colorways・--colorways-file。--out はフォルダ。既定 out/pattern/<文様>_colorways）:
    svg/・png/・pixel/<大きさ>/・paper/（デジタルペーパー）・preview.png（番号付きの見本）・colorways.json・description.md
処理は retrocore.pattern。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from retrocore.pattern import catalog
from retrocore.pattern.convert import (COLOR_PRESETS, DEFAULT_PNG_WIDTH, DEFAULT_PRESET, DEFAULT_SIZE, PatternError,
                                       PatternSettings, make_pattern)
from retrocore.pattern.colorways import (DEFAULT_PAPER, DEFAULT_PAPER_REPEAT, PAPER_FORMATS, SETS, load_colorways,
                                         make_colorway_pack, parse_colorway_text, select_colorways, with_swapped, zip_pack)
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
    c = p.add_argument_group("色違いのまとめ（色違いのまとめ売り・デジタルペーパー用。--out はフォルダ）")
    c.add_argument("--colorways", default=None, metavar="選び方",
                   help="配色の一覧から選んで、配色ごとにまとめて出す。all・" + "・".join(f"{k}（{v}）" for k, v in SETS.items())
                        + "・配色の名前をカンマ区切り（list で一覧）")
    c.add_argument("--colorways-file", type=Path, default=None,
                   help="自分の配色のファイル（1 行 1 組で 地,柄[,名前]。// から後ろは注記）")
    c.add_argument("--swap", action="store_true", help="それぞれの配色の地と柄を入れ替えた物も足す（数が 2 倍）")
    c.add_argument("--paper", type=int, default=DEFAULT_PAPER,
                   help=f"デジタルペーパーの一辺（画素）。既定 {DEFAULT_PAPER}（300 dpi で 12 インチ）。0 で作らない")
    c.add_argument("--paper-repeat", type=int, default=DEFAULT_PAPER_REPEAT,
                   help=f"デジタルペーパーの横にタイルを何回並べるか。既定 {DEFAULT_PAPER_REPEAT}")
    c.add_argument("--paper-format", choices=PAPER_FORMATS, default=PAPER_FORMATS[0],
                   help="デジタルペーパーの形式。既定 png（2 色の絵なので JPG より小さく、色が崩れない）")
    c.add_argument("--zip", action="store_true", help="まとめたフォルダを 1 つの ZIP にもする（フォルダの横に <フォルダ名>.zip）")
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
    print("色違いの配色（--colorways）:")
    for set_key, set_name in SETS.items():
        print(f"  [{set_key}] {set_name}")
        for k, v in load_colorways().items():
            if v["set"] == set_key:
                print(f"    {k:12s} {v['name']}（{v['name_en']}）  地 {v['ground']}・柄 {v['figure']}")


def _settings(key: str, args) -> PatternSettings:
    return PatternSettings(motif=key, size=args.size, line=args.line, density=args.density, dot_line=args.dot_line,
                           pixel_sizes=_ints(args.pixel_sizes, "--pixel-sizes"), png_width=args.png_width)


def pick_colorways(args):
    """--colorways・--colorways-file・--swap から配色の並びを作る（どちらも無いときは None）。"""
    if args.colorways is None and args.colorways_file is None:
        if args.swap:
            raise PatternError("--swap は --colorways か --colorways-file と一緒に使います")
        return None
    if args.colors or args.palette is not None or args.pick or args.preset != DEFAULT_PRESET:
        raise PatternError("色違いのまとめ（--colorways・--colorways-file）は、--preset・--colors・--palette と一緒に使えません")
    cws = []
    if args.colorways is not None:
        cws += select_colorways(args.colorways)
    if args.colorways_file is not None:
        try:
            cws += parse_colorway_text(args.colorways_file.read_text(encoding="utf-8-sig"))
        except OSError as e:
            raise PatternError(f"配色のファイルを読めません: {e}") from None
    return with_swapped(cws) if args.swap else cws


def run_pack(key: str, args, cws, folder: Path) -> int:
    pack = make_colorway_pack(_settings(key, args), cws, paper=args.paper or None, paper_repeat=args.paper_repeat,
                              paper_format=args.paper_format)
    for w in pack.warnings:
        print(f"警告: {w}", file=sys.stderr)
    for name, data in pack.files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    msg = f"{pack.info['name']}: {len(cws)} 通りの配色を {folder}/ に（{len(pack.files)} ファイル）"
    if args.zip:
        zpath = folder.parent / (folder.name + ".zip")
        zpath.write_bytes(zip_pack(pack.files, folder.name))
        msg += f"・{zpath}"
    print(msg)
    return 0


def run_one(key: str, args, out: Path) -> int:
    settings = _settings(key, args)
    settings.preset = args.preset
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
        cws = pick_colorways(args)
        if args.motif == "all":
            folder = Path(args.out) if args.out else Path("out/pattern")
            for key in MOTIFS:
                if cws is None:
                    run_one(key, args, folder / key)
                else:
                    run_pack(key, args, cws, folder / key)
            return 0
        if args.motif not in MOTIFS:
            raise PatternError(f"知らない文様です: {args.motif}（{', '.join(MOTIFS)}・all・list から選ぶ）")
        if cws is None:
            run_one(args.motif, args, Path(args.out) if args.out else Path("out/pattern") / args.motif)
        else:
            run_pack(args.motif, args, cws, Path(args.out) if args.out else Path("out/pattern") / f"{args.motif}_colorways")
        return 0
    except PatternError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
