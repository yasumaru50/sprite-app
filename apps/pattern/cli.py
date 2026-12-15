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
    python -m apps.pattern seigaiha --colorways wa --texture 1024,2048 --paper 0   # 3D（VRChat・lilToon）の生地テクスチャも
    python -m apps.pattern seigaiha --colorways wa --texture 2048 --liltoon --paper 0   # lilToon のマテリアル集（.unitypackage）も
    python -m apps.pattern seigaiha --stitch 64 --shape circle --border 2 --floss 3750,3865   # クロスステッチのマス目
    python -m apps.pattern seigaiha --stitch 64 --floss blanc --fabric "#1f2a44" --pdf      # 図案の PDF も
    python -m apps.pattern seigaiha --stitch 64 --floss blanc --fabric "#1f2a44" --stitched both   # 刺したように見える見本画像も

出力（<出力名> は --out。既定 out/pattern/<文様>）:
    <出力名>.svg（1 枚のタイル。つなぎ目なし）・<出力名>_sheet.svg（4 × 4 に並べた見本）・<出力名>.png（高解像度のタイル）・
    <出力名>_16.png ほか（ドット絵のタイル。インデックスカラー）・<出力名>_sample.png（並べた見本）・
    <出力名>.json（名前・意味・元の資料・設定）・<出力名>_description.md（説明文の下書き）
    --stitch を付けると、<出力名>_stitch.png（1 画素 ＝ 1 目）・<出力名>_stitch_preview.png（見るための拡大）・
    <出力名>_stitch.json（目の数・色・孤立した目・大きさの表）も
    --pdf も付けると、<出力名>_stitch.pdf（印刷用の図案。英語）も
    --stitched も付けると、<出力名>_stitched_hoop.png・<出力名>_stitched_plain.png（刺したように見える見本画像）も
    --texture 1024,2048 を付けると、<出力名>_tex1024_color.png・_normal.png・_height.png（3D 用の生地のテクスチャ。正方形で
    つなぎ目なし）と <出力名>_tex_preview.png（光を当てた板の見本）も
色違いのまとめ（--colorways・--colorways-file。--out はフォルダ。既定 out/pattern/<文様>_colorways）:
    svg/・png/・pixel/<大きさ>/・paper/（デジタルペーパー）・preview.png（番号付きの見本）・colorways.json・description.md
    --texture を付けると texture/<大きさ>/（配色ごとの色と、共通の normal.png・height.png）・texture_preview.png も
    --liltoon も付けると liltoon/<文様>_liltoon.unitypackage（lilToon の設定済みマテリアル集）も
処理は retrocore.pattern。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from retrocore.pattern import catalog
from retrocore.pattern.convert import (COLOR_PRESETS, DEFAULT_PNG_WIDTH, DEFAULT_PRESET, DEFAULT_SIZE, PatternError,
                                       PatternSettings, make_pattern)
from retrocore.pattern.colorways import (DEFAULT_PAPER, DEFAULT_PAPER_REPEAT, LILTOON_ROOT, PAPER_FORMATS, SETS, load_colorways,
                                         make_colorway_pack, parse_colorway_text, select_colorways, with_swapped, zip_pack)
from retrocore.pattern.motifs import MOTIFS
from retrocore.pattern.texture import MAX_REPEAT as TEXTURE_MAX_REPEAT
from retrocore.pattern.pdf import DEFAULT_PAPER as PDF_DEFAULT_PAPER, PAPERS as PDF_PAPERS
from retrocore.pattern.stitched import (CHOICES as STITCHED_CHOICES, DEFAULT_CHOICE as STITCHED_DEFAULT,
                                        DEFAULT_SIZE as STITCHED_SIZE, SIZE_RANGE as STITCHED_SIZE_RANGE)
from retrocore.pattern.stitch_set import set_names
from retrocore.pattern.pdf import FINISHED_CHOICES
from retrocore.pattern.stitch import (COUNTS, DEFAULT_BORDER, DEFAULT_SHAPE, GRID_EVERY, PREVIEW_SCALE, SHAPES,
                                      load_floss, stitch_from_values)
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
    x = p.add_argument_group("3D 用の生地のテクスチャ（VRChat の lilToon・Unity・Blender。色・ノーマルマップ・ハイトマップ）")
    x.add_argument("--texture", default=None, metavar="大きさ",
                   help="正方形のテクスチャの一辺（画素）をカンマで。例 1024,2048。色違いのまとめでは、ノーマル・ハイトは共通の 1 枚")
    x.add_argument("--texture-repeat", type=int, default=1,
                   help=f"テクスチャの横にタイルを最低いくつ並べるか（1〜{TEXTURE_MAX_REPEAT}）。既定 1。"
                        "縦横の比が 1 でない文様は、正方形に近くなる数を自動で選ぶ")
    x.add_argument("--normal-strength", type=float, default=1.0, help="ノーマルマップの凹凸の強さ。既定 1")
    x.add_argument("--normal-dx", action="store_true",
                   help="ノーマルマップを DirectX 形式に（緑を反転。Unreal など）。既定は OpenGL 形式（Unity・lilToon・Blender）")
    x.add_argument("--sunken", action="store_true", help="柄を低く（彫ったように）する。既定は柄を高く（刺しゅう・織りのように）")
    x.add_argument("--liltoon", action="store_true",
                   help="VRChat の lilToon の設定済みマテリアル集（liltoon/<文様>_liltoon.unitypackage）も作る。"
                        "色違いのまとめ（--colorways）と --texture と一緒に使う。いちばん大きいテクスチャを使う")
    x.add_argument("--liltoon-folder", default=LILTOON_ROOT, metavar="名前",
                   help=f"Unity で読み込んだときのフォルダ（Assets/<名前>/<文様>/。英数字）。既定 {LILTOON_ROOT}")
    t = p.add_argument_group("クロスステッチのマス目（1 画素 ＝ 1 目。--colorways とは一緒に使えない）")
    t.add_argument("--stitch", default=None, metavar="目の数",
                   help="マス目の目の数。64 か 64x48（幅 x 高さ）。ドット絵のタイル（1 ドット ＝ 1 目）を並べて作る")
    t.add_argument("--shape", choices=list(SHAPES), default=None,
                   help=f"形（{'・'.join(f'{k} {v}' for k, v in SHAPES.items())}）。外は刺さない（透明）。既定 {DEFAULT_SHAPE}")
    t.add_argument("--border", type=int, default=None, help=f"形の外側の縁の目の数。0 で無し。既定 {DEFAULT_BORDER}")
    t.add_argument("--floss", default=None, metavar="柄,縁,地",
                   help="DMC の糸の番号で色を決める（例 3750,3865。縁を省くと柄と同じ。地は --stitch-ground のときだけ）。"
                        "番号を書かないときは --preset・--colors の柄の色。使える番号は list で")
    t.add_argument("--border-color", default=None, metavar="#RRGGBB", help="縁の色（--floss を使わないとき）。既定は柄と同じ")
    t.add_argument("--fabric", default=None, metavar="#RRGGBB", help="布の色（見るための PNG の地）。既定は地の色")
    t.add_argument("--stitch-ground", action="store_true", help="地も刺す（既定は刺さない ＝ 布の色のまま。PNG では透明）")
    t.add_argument("--pdf", action="store_true",
                   help="印刷用の図案の PDF（<出力名>_stitch.pdf。英語。表紙・色の表と大きさ・色の図・記号の図・利用の決まり（仮の英文））も作る")
    t.add_argument("--pdf-paper", choices=list(PDF_PAPERS), default=None, help=f"PDF の紙の大きさ。既定 {PDF_DEFAULT_PAPER}")
    t.add_argument("--stitched", nargs="?", const=STITCHED_DEFAULT, choices=list(STITCHED_CHOICES), default=None,
                   help="刺したように見える見本画像（売り場の商品画像用）も作る。hoop 刺しゅう枠に入れる（既定）・"
                        "plain 枠なし（拡大）・both 両方。<出力名>_stitched_hoop.png・_stitched_plain.png")
    t.add_argument("--beads", default=None, metavar="KINDS",
                   help="ビーズ織りの図案も作る。loom（織機）・brick（ブリック）・peyote（ペヨーテ）・all をコンマで。"
                        "<出力名>_beads_<編み方>.png（粒の図）・.txt（英語の文字の図案）。--shape square が向く")
    t.add_argument("--stitched-size", type=int, default=None,
                   help=f"見本画像の一辺の画素（{STITCHED_SIZE_RANGE[0]}〜{STITCHED_SIZE_RANGE[1]}）。既定 {STITCHED_SIZE}")
    t.add_argument("--stitch-set", choices=set_names(), default=None,
                   help="配色の組（retrocore/pattern/stitch_sets.json）の全部の配色で、1 つの図案の PDF（<出力名>_set.pdf。英語。"
                        "表紙・由来・配色ごとの糸の番号の表・記号の図・大きさと刺し方・利用の決まり（仮の英文））と、配色を四角に並べた表紙の画像"
                        "（<出力名>_set_cover.png。2000 × 2000 画素）も作る。ほかの出力は組の 1 番の配色で作る。--floss・--fabric とは一緒に使えない。"
                        "wa12 は和の 12 配色（青海波で作った組）、asanoha12・shippo12・uroko12・yagasuri12 はその文様のために選んだ組"
                        "（七宝・鱗は --stitch-tile を書かなければタイル 16 目）")
    t.add_argument("--pdf-shop", default=None, metavar="名前",
                   help="PDF の利用の決まりに入れるショップの名前（英数字。--pdf か --stitch-set と一緒に）。"
                        "書くと仮の英文をやめて、この名前を入れた本番の英文にする")
    t.add_argument("--pdf-finished", choices=list(FINISHED_CHOICES), default=None,
                   help="刺した完成品の扱い（sell-small: 自分で手刺しした物を少量なら売ってよい・personal: 個人で楽しむだけ）。"
                        "既定 sell-small。--pdf-shop と一緒に")
    t.add_argument("--pdf-contact", default=None, metavar="文",
                   help='利用の決まりの問い合わせ先の 1 行（英語。例 "message me on Etsy"）。既定は「買った店から連絡を」。--pdf-shop と一緒に')
    t.add_argument("--stitch-tile", type=int, default=None,
                   help="並べるタイルの大きさ（目）。既定は 16〜64 目で、この文様に描けて 2 回以上並び、幅と高さを割り切るいちばん大きい物")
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
    print("DMC の糸の番号（--floss。目安の色は公式の値ではない）:")
    for k, v in load_floss().items():
        print(f"  {k:10s} {v['name']}（{v['name_ja']}）  目安 {v['hex']}")


def _settings(key: str, args) -> PatternSettings:
    return PatternSettings(motif=key, size=args.size, line=args.line, density=args.density, dot_line=args.dot_line,
                           pixel_sizes=_ints(args.pixel_sizes, "--pixel-sizes"), png_width=args.png_width,
                           textures=_ints(args.texture, "--texture") if args.texture else (),
                           texture_repeat=args.texture_repeat, normal_strength=args.normal_strength,
                           normal_dx=args.normal_dx, sunken=args.sunken)


def _stitch(args):
    return stitch_from_values(args.stitch, tile=args.stitch_tile, shape=args.shape, border=args.border,
                              border_color=args.border_color, stitch_ground=args.stitch_ground, floss=args.floss,
                              fabric=args.fabric, pdf=args.pdf, pdf_paper=args.pdf_paper, stitched=args.stitched,
                              stitched_size=args.stitched_size, stitch_set=args.stitch_set, pdf_shop=args.pdf_shop,
                              pdf_finished=args.pdf_finished, pdf_contact=args.pdf_contact, beads=args.beads)


def pick_colorways(args):
    """--colorways・--colorways-file・--swap から配色の並びを作る（どちらも無いときは None）。"""
    if args.colorways is None and args.colorways_file is None:
        if args.swap:
            raise PatternError("--swap は --colorways か --colorways-file と一緒に使います")
        return None
    if _stitch(args) is not None:
        raise PatternError("クロスステッチのマス目（--stitch）は、色違いのまとめ（--colorways・--colorways-file）と一緒に使えません")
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
                              paper_format=args.paper_format, liltoon=args.liltoon, liltoon_root=args.liltoon_folder)
    for w in pack.warnings:
        print(f"警告: {w}", file=sys.stderr)
    for name, data in pack.files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    msg = f"{pack.info['name']}: {len(cws)} 通りの配色を {folder}/ に（{len(pack.files)} ファイル）"
    tex = pack.info["settings"].get("texture")
    if tex:
        msg += (f"・生地のテクスチャ {'・'.join(str(z) for z in tex['sizes'])} px（タイル {tex['tiles'][0]} × {tex['tiles'][1]} 個"
                f"・伸び縮み {tex['stretch_pct']}%）")
    lil = pack.info["settings"].get("liltoon")
    if lil:
        msg += f"・lilToon のマテリアル {lil['materials']} 個（liltoon/{key}_liltoon.unitypackage）"
    if args.zip:
        zpath = folder.parent / (folder.name + ".zip")
        zpath.write_bytes(zip_pack(pack.files, folder.name))
        msg += f"・{zpath}"
    print(msg)
    return 0


def run_one(key: str, args, out: Path) -> int:
    if args.liltoon:
        raise PatternError("lilToon のマテリアル集（--liltoon）は、色違いのまとめ（--colorways・--colorways-file）と一緒に使います")
    settings = _settings(key, args)
    settings.preset = args.preset
    settings.stitch = _stitch(args)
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
    if "texture" in res.info:
        tx = res.info["texture"]
        print(f"  生地のテクスチャ: {out}_tex<大きさ>_color.png・_normal.png・_height.png（{'・'.join(str(z) for z in tx['sizes'])} px・"
              f"タイル {tx['tiles'][0]} × {tx['tiles'][1]} 個・伸び縮み {tx['stretch_pct']}%）・{out}_tex_preview.png")
    if "stitch" in res.info:
        st = res.info["stitch"]
        print(f"  マス目: {st['total'][0]} × {st['total'][1]} 目・刺す目 {st['stitches']}・孤立した目 {st['isolated']}"
              f"（{out}_stitch.png ほか）")
        if "pdf" in st:
            print(f"  図案の PDF: {out}_stitch.pdf（{st['pdf']['pages']} ページ・{st['pdf']['paper']}）")
        if "stitched" in st:
            sd = st["stitched"]
            for f in sd["frames"]:
                print(f"  見本画像: {out}_stitched_{f}.png（{sd['size'][0]} × {sd['size'][1]} 画素・1 目 {sd['cell_px'][f]} 画素）")
        for k, (bw, bh) in st.get("beads", {}).items():
            print(f"  ビーズの図案（{k}）: {out}_beads_{k}.png・{out}_beads_{k}.txt（{bw} × {bh} 粒）")
        if "set" in st:
            ss = st["set"]
            print(f"  配色の組 {ss['name']}（{ss['count']} 通り）: {out}_set.pdf（{ss['pages']} ページ・{ss['paper']}）・"
                  f"{out}_set_cover.png（{ss['cover'][0]} × {ss['cover'][1]} 画素）")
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
