"""Still App の CLI。

    python -m apps.still 入力.png --mode pc98 --out out/still/部屋        # → 部屋.png（インデックスカラー）と 部屋.json
    python -m apps.still 入力.png --width 160                             # グリッド検出の代わりに横 160 マスに縮める
    python -m apps.still 入力.png --colors 8 --no-4bit --max-size 320x200 --canvas 320x200
    python -m apps.still 入力.png --width 600 --tidy-pattern                # ざらついた範囲を 2 色の模様に整える
    python -m apps.still 入力.png --mode modern --tidy-dots                  # 今風（32 色）。孤立したドットをそろえる
    python -m apps.still 写真.jpg --mode photo --smooth strong --outline     # 写真の下書き（横 320）。輪郭の線も引く
    python -m apps.still 写真.jpg --mode photo --width 640 --colors 16 --4bit --dither 2x2   # 空などに 2×2 の網目
    python -m apps.still 写真.jpg --mode photo --aspect 16:9 --anchor 50,20  # 16:9（320×180）に切り抜く（上寄り）
    python -m apps.still 写真.jpg --mode photo --crop 800,300,1200,900       # 写真の一部（X,Y,幅,高さ）だけを横 320 マスに
    python -m apps.still 写真.jpg --mode photo --crop 800,300,1200,900 --clear-corners --clear 5,40 --clear-color 3 --out out/still/灯籠
                                                                             # 周りを透明にした PNG（小物・素材用）
    python -m apps.still 部屋.png --save-palette out/still/部屋.gpl           # 使った色を保存（PNG の番号の順）
    python -m apps.still 廊下.png --palette out/still/部屋.gpl                # その色だけで描く（番号がそろう）

--mode は初めの設定（項目の値の組み合わせ）で、どの値も個別のオプション（項目）で変えられる。
    python -m apps.still 入力.png --mode modern --width 600 --smooth weak     # 今風＋色の塊を弱くまとめる
    python -m apps.still 写真.png --mode photo --width 640 --colors 16 --4bit  # 写真の下書き＋16 色＋4096 色に丸め
変換は retrocore.still（ブラウザ版と共通）。

色を入れ替えて動かす（変換した PNG・仕上げた PNG に掛ける。変換はし直さない）:
    python -m apps.still animate 夜景.png --effect "点滅 5,1 長さ 6,1 時間 150 四角 10,20,80,30 ずらす" --out out/still/夜景
    python -m apps.still animate 滝.png --effect "cycle 8,9,10,11 ms 100 rect 40,0,20,90 reverse" --scale 2
    python -m apps.still animate 夜景.png --effects 夜景.effects.json      # 画面で保存した効果の設定
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from retrocore.sprite.palette import WRITE_FORMATS, PaletteError, load_palette
from retrocore.still import animate as animate_mod
from retrocore.still import aspect as aspect_mod
from retrocore.still import clear as clear_mod
from retrocore.still import convert as convert_mod
from retrocore.still import crop as crop_mod
from retrocore.still import guide
from retrocore.still.convert import (DEFAULT_MODE, DITHER_CHOICES, MODES, SMOOTH_CHOICES, StillError, StillSettings,
                                     parse_size)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m apps.still",
                                description="AI が描いたドット絵風の 1 枚絵を、決まった色数・格子のドット絵にそろえる")
    p.add_argument("input", type=Path, help="入力の画像（PNG・JPEG。HEIC は読めない）")
    p.add_argument("--out", "-o", default=None,
                   help="出力名（拡張子なし。<出力名>.png と <出力名>.json を書く。既定 out/still/<入力の名前>）")
    p.add_argument("--mode", choices=list(MODES), default=DEFAULT_MODE,
                   help="初めの設定（項目の値の組み合わせ）。下の項目で 1 つずつ変えられる。pc98（既定）: " + guide.mode_help("pc98")
                   + "。modern: " + guide.mode_help("modern") + "。photo: " + guide.mode_help("photo"))
    # ここから下は工程の順（向き → 切り抜き → マス目 → 色の塊 → 減色 → 似た色 → ディザ → 孤立したドット → 模様 → 輪郭 → 余白）。
    # どれも初めの設定（--mode）の値を 1 つずつ変える
    g = p.add_argument_group("項目（初めの設定の値を 1 つずつ変える。工程の順）")
    g.add_argument("--orient", dest="orient", action="store_const", const=True, default=None,
                   help=guide.cli_help("orient", "写真の下書きでは既定で入"))
    g.add_argument("--no-orient", dest="orient", action="store_const", const=False,
                   help="写真の向き（EXIF）を直さない")
    g.add_argument("--crop", default=None, metavar="X,Y,幅,高さ",
                   help=guide.cli_help("crop", "数は元の画像の画素（--orient のときは向きを直した後の座標）の整数。"
                                       "マス目を探す・縮める・--aspect の前に切り抜き、--width は切り抜いた部分に効く。"
                                       "はみ出す四角はエラー。切り抜く幅は仕上がりの横のマス数の 3 倍以上が目安"))
    g.add_argument("--grid", dest="find_grid", action="store_const", const=True, default=None,
                   help="ドットのマス目を自動で見つける（98・今風の既定。写真の下書きで使うとき。--width とは一緒に使えない）")
    g.add_argument("--width", type=int, default=None,
                   help=guide.cli_help("width", "写真の下書きの既定は 320"))
    g.add_argument("--aspect", default=None,
                   help=guide.cli_help("aspect", "幅:高さ を正の整数どうしで。例 16:9・16:10・4:3・3:2・1:1・21:9・1200:630。"
                                       "既定は元のまま（余白を足すときは --canvas）。横のマス数で分けるときは入力の段階で、"
                                       "マス目を探すときは見つけたマス目のままマス単位で切る"))
    g.add_argument("--anchor", default=None,
                   help=guide.cli_help("anchor", "横,縦 で。既定 50,50。50,0 は上寄せ、0,50 は左寄せ。--aspect のときだけ使う"))
    g.add_argument("--max-size", default=None, help=guide.cli_help("max_size", "幅x高さ。例 640x400"))
    g.add_argument("--smooth", choices=list(SMOOTH_CHOICES), default=None,
                   help=guide.cli_help("smooth", "off しない・weak 弱・medium 中・strong 強。写真の下書きの既定は medium、ほかは off"))
    g.add_argument("--colors", type=int, default=None, help=guide.cli_help("colors"))
    g.add_argument("--4bit", dest="four_bit", action="store_const", const=True, default=None,
                   help=guide.cli_help("four_bit", "98 の既定"))
    g.add_argument("--no-4bit", dest="four_bit", action="store_const", const=False,
                   help="色を 4096 色に丸めない（今風・写真の下書きの既定）")
    g.add_argument("--keep-darkest", dest="keep_darkest", action="store_const", const=True, default=None,
                   help=guide.cli_help("keep_darkest", "どの初めの設定でも既定で入"))
    g.add_argument("--no-keep-darkest", dest="keep_darkest", action="store_const", const=False,
                   help="いちばん暗い色をパレットに取っておかない")
    g.add_argument("--merge-similar", dest="merge_similar", action="store_const", const=True, default=None,
                   help=guide.cli_help("merge_similar", "今風の既定。98・写真の下書きでも使える"))
    g.add_argument("--no-merge-similar", dest="merge_similar", action="store_const", const=False,
                   help="見た目でほぼ同じ色をまとめない")
    g.add_argument("--dither", choices=list(DITHER_CHOICES), default=None,
                   help=guide.cli_help("dither", "off しない・2x2 5 段・4x4 17 段。どの初めの設定でも既定は off"))
    g.add_argument("--tidy-dots", dest="tidy_dots", action="store_const", const=True, default=None,
                   help=guide.cli_help("tidy_dots", "まわり 8 ドットに同じ色が無く、7 つ以上が同じ色のドット。写真の下書きでは既定で入"))
    g.add_argument("--no-tidy-dots", dest="tidy_dots", action="store_const", const=False,
                   help="孤立したドットをそろえない（写真の下書きで切にするとき）")
    g.add_argument("--tidy-pattern", dest="tidy_pattern", action="store_const", const=True, default=None,
                   help=guide.cli_help("tidy_pattern", "2×2 の模様。既定は切"))
    g.add_argument("--outline", dest="outline", action="store_const", const=True, default=None,
                   help=guide.cli_help("outline", "暗い方の側に引く。既定は切"))
    g.add_argument("--canvas", default=None, help=guide.cli_help("canvas", "幅x高さ"))
    g.add_argument("--clear", action="append", default=None, metavar="X,Y",
                   help=guide.cli_help("clear", "--clear は出力のドットの位置（余白も含む。左上が 0,0）を指し、そのドットと同じ色で"
                                       "上下左右につながった所を透明にする。何度でも書ける。工程のいちばん最後（余白の後）。"
                                       "PNG はインデックスカラーのまま、パレットの終わりに透明の番号を足す（色の番号は変えない）。"
                                       "絵の外・すでに透明な所は警告して飛ばす"))
    g.add_argument("--clear-color", action="append", default=None, metavar="番号",
                   help="パレットの番号の色のドットを全部透明にする（何度でも書ける。使われなくなった色もパレットに残す）")
    g.add_argument("--clear-corners", action="store_true", default=None,
                   help="4 つの角のドットを --clear で指したのと同じにする（角が同じ塊なら 1 回分）。背景が 1〜2 色の絵の周りを 1 回で透明に")
    pal = p.add_argument_group("パレット（ほかの絵と色をそろえる）")
    pal.add_argument("--palette", type=Path, default=None, metavar="FILE", help=guide.extra_help("palette", ".hex・.gpl・.png"))
    pal.add_argument("--save-palette", type=Path, action="append", default=None, metavar="FILE",
                     help=guide.extra_help("save_palette", ".hex・.gpl。何度でも指定できる"))
    p.add_argument("-q", "--quiet", action="store_true", help="結果の表示を減らす")
    return p


def settings_from_args(args) -> StillSettings:
    if args.anchor is not None and args.aspect is None:
        raise ValueError("切る位置（--anchor）は、比率（--aspect）と一緒に使ってください")
    if args.find_grid and args.width is not None:
        raise ValueError(f"--grid（マス目を探す）と --width {args.width}（横のマス数で分ける）は一緒に使えません")
    s = StillSettings.from_mode(
        args.mode, orient=args.orient, crop=None if args.crop is None else crop_mod.parse_crop(args.crop),
        find_grid=args.find_grid, width=args.width,
        max_size=None if args.max_size is None else parse_size(args.max_size, "大きさの上限"),
        aspect=None if args.aspect is None else aspect_mod.parse_aspect(args.aspect),
        anchor=None if args.anchor is None else aspect_mod.parse_anchor(args.anchor),
        smooth=args.smooth, colors=args.colors, four_bit=args.four_bit, keep_darkest=args.keep_darkest,
        merge_similar=args.merge_similar, dither=args.dither, tidy_dots=args.tidy_dots, tidy_pattern=args.tidy_pattern,
        outline=args.outline, canvas=None if args.canvas is None else parse_size(args.canvas, "キャンバス"),
        clear=clear_mod.parse_clear({"points": args.clear or [], "colors": args.clear_color or [],
                                     "corners": bool(args.clear_corners)}))
    if args.palette is not None:
        try:
            s.palette = load_palette(args.palette)
        except PaletteError as e:
            raise ValueError(str(e)) from e
    for sp in args.save_palette or []:
        if sp.suffix.lower() not in WRITE_FORMATS:
            raise ValueError(f"--save-palette は {' / '.join(WRITE_FORMATS)} のファイルで指定してください: {sp}")
    s.validate()
    return s


def out_base(args) -> Path:
    if args.out:
        base = Path(args.out)
        return base.with_suffix("") if base.suffix.lower() in (".png", ".json") else base
    return Path("out") / "still" / args.input.stem


# ---- 色を入れ替えて動かす（サブコマンド animate） ----

def build_animate_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m apps.still animate",
                                description=guide.animate_help("animate") + "（" + guide.ANIMATE["animate"]["suits"] + "）")
    p.add_argument("input", type=Path, help="Still の変換の結果の PNG か、仕上げた PNG（インデックスカラーなら PNG のパレットの順が色の番号）")
    p.add_argument("--effect", "-e", action="append", default=None, metavar="効果",
                   help="効果を 1 行で（何度でも書ける。4 つまで）。例 \"点滅 5,1 長さ 6,1 時間 150 四角 10,20,80,30 ずらす\"・"
                        "\"回す 8,9,10,11 時間 100 逆\"。英字のキーでも書ける（blink・cycle・len・ms・rect・stagger・seed・reverse）。"
                        "点滅: " + guide.animate_help("blink") + "。回す: " + guide.animate_help("cycle") + "（"
                        + guide.ANIMATE["cycle"]["care"] + "）。ずらす: " + guide.animate_help("stagger") + "。四角: "
                        + guide.animate_help("rects", "省けば絵の全体") + "。時間・長さ: " + guide.animate_help("timing"))
    p.add_argument("--effects", type=Path, default=None, metavar="FILE",
                   help="効果の設定の JSON（画面の「設定を保存」で保存したもの・出力の JSON）。--effect を足すと後ろに足す")
    p.add_argument("--scale", type=int, default=None,
                   help=f"GIF の拡大（{animate_mod.MIN_SCALE}〜{animate_mod.MAX_SCALE} 倍。既定 {animate_mod.DEFAULT_SCALE}）")
    p.add_argument("--out", "-o", default=None,
                   help="出力名（拡張子なし。<出力名>.gif と <出力名>.json を書く。既定 out/still/<入力の名前>_anim）")
    p.add_argument("-q", "--quiet", action="store_true", help="結果の表示を減らす")
    return p


def animate_settings_from_args(args) -> "animate_mod.AnimateSettings":
    values: dict = {"effects": []}
    if args.effects is not None:
        try:
            loaded = json.loads(args.effects.read_text(encoding="utf-8"))
        except OSError as e:
            raise ValueError(f"効果の設定のファイルを読めません: {args.effects}（{e.strerror}）") from e
        except json.JSONDecodeError as e:
            raise ValueError(f"効果の設定のファイルが JSON として読めません: {args.effects}") from e
        if not isinstance(loaded, dict) or not isinstance(loaded.get("effects"), list):
            raise ValueError(f"効果の設定のファイルに effects（効果の並び）がありません: {args.effects}")
        values["effects"] = list(loaded["effects"])
        if "scale" in loaded:
            values["scale"] = loaded["scale"]
    for i, text in enumerate(args.effect or []):
        values["effects"].append(animate_mod.parse_effect_text(text, len(values["effects"]) + 1))
    if args.scale is not None:
        values["scale"] = args.scale
    return animate_mod.AnimateSettings.from_dict(values)


def animate_main(argv: list[str]) -> int:
    parser = build_animate_parser()
    args = parser.parse_args(argv)
    try:
        settings = animate_settings_from_args(args)
    except ValueError as e:
        parser.error(str(e))
    if not args.input.is_file():
        print(f"エラー: 入力のファイルがありません: {args.input}", file=sys.stderr)
        return 1
    try:
        out = animate_mod.animate_bytes(args.input.read_bytes(), args.input.name, settings)
    except animate_mod.AnimateError as e:
        print(f"エラー（{args.input.name}）: {e}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        print(f"エラー（{args.input.name}）: {convert_mod.friendly_error(e)}", file=sys.stderr)
        return 1
    if args.out:
        base = Path(args.out)
        base = base.with_suffix("") if base.suffix.lower() in (".gif", ".json") else base
    else:
        base = Path("out") / "still" / f"{args.input.stem}_anim"
    base.parent.mkdir(parents=True, exist_ok=True)
    gif, js = Path(f"{base}.gif"), Path(f"{base}.json")
    gif.write_bytes(out["gif"])
    js.write_bytes(out["json"].encode("utf-8"))
    info = out["info"]
    for w in info["warnings"]:
        print(f"警告（{args.input.name}）: {w}", file=sys.stderr)
    if not args.quiet:
        print(f"{args.input.name}: {info['width']}×{info['height']} ドット、パレット {len(info['palette'])} 色"
              f"（{'PNG のパレットの順' if info['indexed_png'] else '暗い順'}）→ {info['frames']} コマ（GIF では "
              f"{len(info['gif']['durations'])} 枚）、1 周 {info['loop_ms']} ミリ秒、拡大 {info['scale']} 倍")
        for i, e in enumerate(info["effects"]):
            where = "絵の全体" if not e["rects"] else "・".join("四角 " + ",".join(map(str, r)) for r in e["rects"])
            how = animate_mod.MODE_LABELS[e["mode"]] + (
                f"（{animate_mod.DIRECTION_LABELS[e['direction']]}）" if e["mode"] == "cycle"
                else f"（ずらす 塊 {e['blobs']} 個・種 {e['seed']}）" if e.get("stagger") else "")
            out_note = sum(e["outside"])
            print(f"  効果 {i + 1}: {how} 色 {','.join(map(str, e['colors']))}・長さ {','.join(map(str, e['lengths']))}・"
                  f"時間 {e['ms']} ミリ秒・{where} → 動くドット {e['moving']}"
                  + (f"（並びの色は場所の外にも {out_note} ドット。外は動きません）" if out_note else ""))
        print(f"  → {gif}\n  → {js}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "animate":
        return animate_main(list(argv[1:]))
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = settings_from_args(args)
    except ValueError as e:
        parser.error(str(e))
    if not args.input.is_file():
        print(f"エラー: 入力のファイルがありません: {args.input}", file=sys.stderr)
        return 1
    try:
        out = convert_mod.convert_still_bytes(args.input.read_bytes(), args.input.name, settings)
    except StillError as e:
        print(f"エラー（{args.input.name}）: {e}", file=sys.stderr)
        if e.candidates:
            print("  --width の候補:", file=sys.stderr)
            for c in e.candidates:
                print(f"    --width {c['width']}（{c['width']}×{c['height']} ドット。{c['note']}）", file=sys.stderr)
        return 1
    except (OSError, ValueError) as e:
        print(f"エラー（{args.input.name}）: {convert_mod.friendly_error(e)}", file=sys.stderr)
        return 1
    base = out_base(args)
    base.parent.mkdir(parents=True, exist_ok=True)
    png, js = Path(f"{base}.png"), Path(f"{base}.json")
    png.write_bytes(out["png"])
    js.write_bytes(out["json"].encode("utf-8"))
    info = out["info"]
    for sp in args.save_palette or []:
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(convert_mod.palette_text(out["result"].palette, sp.name), encoding="utf-8", newline="\n")
    for w in info["warnings"]:
        print(f"警告（{args.input.name}）: {w}", file=sys.stderr)
    if not args.quiet:
        d = info["dots"]
        how = (f"グリッド検出（1 ドット {d['dot_size']:.1f}px）" if d["method"] == "grid"
               else f"--width {d['width']}（1 マス {d['cell_size'][0]:.1f}×{d['cell_size'][1]:.1f}px）")
        if info.get("photo", {}).get("smooth"):
            name = "写真の下書き" if info["settings"]["mode"] == "photo" else "色の塊をまとめる"
            how = f"{name}（まとめの強さ {info['photo']['smooth']['level']}）、" + how
        print(f"{args.input.name}: {how} → {info['picture']['width']}×{info['picture']['height']} ドット、"
              f"{info['colors']['used']} 色" + (f"、キャンバス {info['width']}×{info['height']}" if info["canvas"] else ""))
        if "crop" in info:
            r = info["crop"]["rect"]
            print(f"  四角く切り抜き（X {r[0]}・Y {r[1]}・幅 {r[2]}・高さ {r[3]}。元の画像は {info['input']['width']}×"
                  f"{info['input']['height']}px）")
        if "aspect" in info:
            a, c = info["aspect"], info["aspect"]["cut"]
            where = "入力の段階" if a["stage"] == "input" else "マス単位"
            print(f"  比率 {a['ratio'][0]}:{a['ratio'][1]} に{where}で切り抜き（切る位置 {a['anchor'][0]},{a['anchor'][1]}。"
                  f"切り落とした画素 左 {c['left']}・上 {c['top']}・右 {c['right']}・下 {c['bottom']}）")
        if "preset" in info:
            print(f"  初めの設定（{info['preset']['name']}）から変えた項目: {', '.join(info['preset']['changed'])}")
        if "similar" in info:
            print(f"  似た色をまとめた組 {info['similar']['merged']}")
        if "dither" in info:
            print(f"  網目を入れたドット {info['dither']['changed']}（網目の範囲 {info['dither']['area']}）")
        if "tidy_dots" in info:
            print(f"  孤立したドットを置き換えた数 {info['tidy_dots']['changed']}")
        if "outline" in info:
            print(f"  輪郭の線を引いたドット {info['outline']['drawn']}")
        if "pattern" in info:
            t = info["pattern"]
            print(f"  模様を整えた範囲 {t['regions']} か所、変えたドット {t['changed']}")
        if "clear" in info:
            c = info["clear"]
            how = (["四隅から"] if "corners" in c else []) + [f"つながった所 {len(c.get('points', []))} か所"] * bool(c.get("points")) \
                + [f"その色を全部 {len(c.get('colors', []))} 色"] * bool(c.get("colors"))
            print(f"  透明にしたドット {c['cleared']}（{'・'.join(how)}。透明の番号 {c['index']}）")
        if args.palette is not None:
            print(f"  パレット {args.palette.name}（{len(info['palette'])} 色。ファイルの順のまま）の色だけで描きました")
        print(f"  → {png}\n  → {js}")
        for sp in args.save_palette or []:
            print(f"  → {sp}（パレット {len(info['palette'])} 色。PNG の番号の順）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
