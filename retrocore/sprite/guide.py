"""Sprite App の説明の文（ブラウザ版の「？」と CLI の --help で共通）。

画面と CLI の両方にある設定ごとに、3 行の決まった形で書く（Still App の説明と同じ形）:

- `lead`: 「オンにすると」（印を付ける項目）・「選ぶと」（選ぶ項目）・「入れると」（数や文字を入れる項目）
- `care`: 「気を付けること」
- `suits`: 「向いている絵」（向いている使い方）

`cli` は CLI のオプション（画面の「？」の最後の行に出す）。ブラウザ版は tools/build_sprite_web.py の `settings_spec()` の
`guide` から読み、CLI は `cli_help()` で `lead` の文を --help に使う（CLI だけの補足・既定値・書き方の例は `note` で足す）。
画面だけの短い注意（「半角英数字」など）と CLI だけのオプションは、ここには入れない。出力（PNG・JSON・GIF）には関わらない。
"""

from __future__ import annotations

from .compare import spec as _compare_spec
from .convert import MAX_COLORS
from .frames import DEFAULT_DURATION as FRAME_DURATION, MAX_SHIFT_Y
from .join import HEIGHT_MAX_RATIO
from .motion.breathe import SMALL_PART_AREA, SMALL_PART_HEIGHT
from .simplify import DEFAULT_COLORS

# 1 行目の見出し（項目の種類ごと）
LEAD_LABELS = {"check": "オンにすると", "select": "選ぶと", "value": "入れると"}
LINE_LABELS = {"care": "気を付けること", "suits": "向いている絵"}

_CMP = _compare_spec()

# 項目（画面の上から順）。kind は 1 行目の見出しの種類、cli は CLI のオプション（compare は CLI の compare の中のオプション）
ITEMS = {
    # ---- 入力 ----
    "frames": {
        "kind": "select", "cli": "--frames",
        "lead": "横に何コマも並んだ絵をコマに分け、同じ大きさ・同じ足元のシートにする",
        "care": "コマの間に背景だけのすき間が要る。縦にも並んだ絵は、上の段から順に 1 本の動きにする",
        "suits": "歩き・走りなど、同じキャラが横に何コマも並んだ AI の絵",
    },
    "join": {
        "kind": "select", "cli": "--join",
        "lead": "何枚かのファイルを、並べた順につなげて 1 つの動きにする（1 枚の中のコマは何コマでもよい）",
        "care": "ドットの大きさはファイルごとに見つけ、色は全部で 1 つ。つなぎ目のコマは混ぜない",
        "suits": "長い動き（ダンスなど）を AI に何枚かに分けて描かせたとき",
    },
    "join_match_height": {
        "kind": "check", "cli": "--join-match-height",
        "lead": "ファイルごとにキャラの高さが違うとき、いちばん小さいファイルに合わせる",
        "care": (f"しゃがみ・ジャンプだけのファイルがあると、ほかが小さくなる。"
                 f"違いが {round(HEIGHT_MAX_RATIO * 100)}% より大きいときは合わせない"),
        "suits": "同じ大きさのはずが、ファイルごとに少し違う大きさで描かれたとき",
    },
    "anims": {
        "kind": "check", "cli": "--anims",
        "lead": "ファイルごとに動きの名前（idle・walk など）を付け、1 つのシート（1 つの動き＝1 行）にまとめる",
        "care": "色・コマの大きさ・地面の高さは全部の動きで同じ。まばたき・重ね・範囲などは使えない",
        "suits": "ゲームで 1 つのキャラに立ち・歩き・走りなどを持たせて切り替えるとき",
    },
    "frame_order": {
        "kind": "value", "cli": "--frame-order",
        "lead": "シートに並べるコマの順番（元の絵の左から 1, 2, …。空なら左から順）",
        "care": "縦にも並んだ絵は上の段から数える。番号の後に r を付けると左右に裏返して使う（例 2r）",
        "suits": "行って戻る歩き（1,2,3,2）、回る動き（1,2,3,2r）",
    },
    "frame_duration": {
        "kind": "value", "cli": "--frame-duration",
        "lead": f"1 コマの表示時間（ミリ秒。既定 {FRAME_DURATION}）。150,100 のようにコマごとにも書ける",
        "care": "コマごとに書くときは、数を順番の数と同じにする",
        "suits": "歩きは 150、走りは 100 くらいが目安",
    },
    # ---- 動き（1 枚の絵） ----
    "motion": {
        "kind": "select", "cli": "--motion",
        "lead": "変換した結果から動きを作り、スプライトシート（PNG と JSON）にする",
        "care": "うまく作れない形なら作らずに理由を知らせる（変換した結果は変わらない）",
        "suits": "キャラが 1 人だけの立ち絵",
    },
    "motion_spec": {
        "kind": "select", "cli": "--motion-spec",
        "lead": "動きを、フレームごとの数の表（.motion.json。行＝フレーム、列＝動かし方）で作る",
        "care": "作れない行が 1 つでもあれば、シートは作らずに全部の行の問題を知らせる",
        "suits": "慣れてから。呼吸などを少しだけ変えたい・動かす範囲を決めたいとき",
    },
    "fx": {
        "kind": "select", "cli": "--fx",
        "lead": "！・汗・ハート・Zzz などのエフェクトを、頭の上・顔・体のまわりに重ねる",
        "care": "キャラのシートは変わらない（エフェクトは別のシート。ゲームでは子のスプライトにする）",
        "suits": "驚き・照れ・眠りなど、気持ちを見せたいとき",
    },
    "fx_offset": {
        "kind": "value", "cli": "--fx-offset",
        "lead": "自動で決めた置く場所から、エフェクトをずらす（ドット。右と下が +）",
        "care": "顔の上半分（青ざめ）はおおよその位置。左右反転のシートでは左右も反転する",
        "suits": "自動の場所が少しずれて見えるとき",
    },
    "fx_end": {
        "kind": "select", "cli": "--fx-end",
        "lead": "1 回で終わるエフェクト（！・汗・電球など）の終わり方（最後の形で止めるか、消すか）",
        "care": "くり返すエフェクトでは使わない",
        "suits": "止めて残す＝気持ちを見せ続けるとき。消す＝一瞬だけ見せるとき",
    },
    # ---- 変換の設定 ----
    "dot_size": {
        "kind": "value", "cli": "--dot-size",
        "lead": "元の絵のドット 1 個が何画素か（小数も可。例 6.5）。空なら自動",
        "care": "入れると「格子が見つからない」の判定をしない。つなげるときは全部のファイルに同じ大きさ",
        "suits": "自動でうまく見つからない絵（見つからないときは候補が出る）",
    },
    "colors": {
        "kind": "value", "cli": "--colors",
        "lead": f"残す色の数の上限（1〜{MAX_COLORS}。既定 {DEFAULT_COLORS}）。透明は数えない",
        "care": "上限なので、見分けのつかない近い色はまとめて、少なくなることがある",
        "suits": "ふつうは既定のまま。服と髪などが同じ色になるときは増やす",
    },
    "cleanup": {
        "kind": "select", "cli": "--cleanup・--no-cleanup",
        "lead": "余計なドット（にじみ・孤立したドット）を、まわりの色に置き換える強さ",
        "care": "新しい色は作らない。強いほど、わざと置いた 1 ドットも消えやすい",
        "suits": "AI のにじみ・ゴミが多い絵ほど強く",
    },
    "outline": {
        "kind": "select", "cli": "--outline・--no-outline",
        "lead": "キャラの外側の輪郭（シルエットの縁）を整える",
        "care": "「細く」は、2 ドットの太さになった外側の輪郭を 1 ドットにする",
        "suits": "輪郭が途切れた絵（自動）。コマの絵などで輪郭が太くなったとき（細く）",
    },
    "palette": {
        "kind": "value", "cli": "--palette",
        "lead": "選んだパレット（.hex・.gpl。.png は絵の中の色）の色だけで描く",
        "care": "別の色だった部品がパレットの同じ色になったときは知らせる",
        "suits": "別のキャラや素材と色をそろえたいとき",
    },
    # ---- コマの切り分けとそろえ方 ----
    "frame_count": {
        "kind": "value", "cli": "--frame-count",
        "lead": "絵に並んでいるコマの数。空なら自動で数える",
        "care": "数が違えば作らずに知らせる。段に分けた数と合わなければ、横のすき間だけで数える",
        "suits": "コマの数が分かっていて、合っているか確かめたいとき",
    },
    "align": {
        "kind": "select", "cli": "--align",
        "lead": "コマごとの左右の位置を、何に合わせるか",
        "care": "画面には「頭の形を重ねる」「頭の真ん中」だけを出す（CLI は center・none も）",
        "suits": "ふつうは頭の形を重ねる。頭の形がコマで大きく違うときは頭の真ん中",
    },
    "align_y": {
        "kind": "select", "cli": "--align-y",
        "lead": "コマごとの上下の位置を、何に合わせるか",
        "care": "ジャンプで宙に浮くコマがあるときは「元の絵の高さを保つ」",
        "suits": "歩きは足元、足が地面から離れる走り・跳びは頭の高さ",
    },
    "frame_shift_y": {
        "kind": "value", "cli": "--frame-shift-y",
        "lead": "元のコマごとに、そろえた位置から何ドット上げ下げするか（− が上。例 0,-3,-6,0）",
        "care": f"数は元のコマの数と同じ。−{MAX_SHIFT_Y}〜{MAX_SHIFT_Y} ドットで、シートはそのぶん広がる",
        "suits": "ジャンプの高さが自動でうまく出ないとき",
    },
    "frame_root_y": {
        "kind": "select", "cli": "--frame-root-y",
        "lead": "フレームごとに体全体を上下にずらす（ドット。− が上）",
        "care": "数は順番の数と同じ。はみ出す分は透明の行を足す",
        "suits": "走りで体ごと跳ねて見せるとき",
    },
    "steady": {
        "kind": "select", "cli": "--steady",
        "lead": "上の方（頭のあたり）で 1 コマ目と違う小さな点・短い線を、1 コマ目の色に戻す",
        "care": "腕・脚・目や口の形の違いは戻さない（迷ったら何もしない）",
        "suits": "AI のコマで、頭のあたりがちらちらするとき",
    },
    "keep_small_parts": {
        "kind": "check", "cli": "--keep-small-parts",
        "lead": "縮める・伸ばすときに、目・頬などの小さな部品の長さを変えない",
        "care": f"小さな部品は、同じ色の塊で縦 {SMALL_PART_HEIGHT} ドット以下・面積 {SMALL_PART_AREA} ドット以下",
        "suits": "呼吸・うなずく・伸びで、目がつぶれたり伸びたりするとき",
    },
    "same": {
        "kind": "value", "cli": "--same-as-first・--same-band",
        "lead": "1 コマ目の範囲（頭など）を、2 コマ目からのいちばん合う位置にそのまま写す",
        "care": "合い方が低い・境目に段差ができる・目や口に腕が入るコマは写さずに理由を出す",
        "suits": "コマごとに顔が少しずつ違って見えるとき",
    },
    # ---- 保存 ----
    "canvas": {
        "kind": "select", "cli": "--canvas-multiple・--canvas-align",
        "lead": "保存する絵の幅と高さを、選んだ数の倍数にする（透明な余白を足すだけ）",
        "care": "JSON の pivot・ground_y は余白の分ずれる。余りが奇数なら右（中央では下も）に 1 ドット多い",
        "suits": "ゲームのエンジンで 16 の倍数などにそろえたいとき",
    },
    "items": {
        "kind": "check", "cli": "--items",
        "lead": "切り分けた素材を 1 つずつ、余白を切り詰めた別の PNG にも保存する",
        "care": "順番・r・上げ下げ・そろえ方・左右反転は使わない。動きをまとめるときは使えない",
        "suits": "家具・小物などを 2×2 などに並べて 1 枚で描かせたとき",
    },
    # ---- 直したシートを読み戻す ----
    "readback": {
        "kind": "select", "cli": "--readback",
        "lead": "直したシートと元の JSON から、JSON・GIF・左右反転のシートなどを作り直す",
        "care": "直したドットはそのまま使う。新しい色・半透明は知らせるだけ（勝手に直さない）",
        "suits": "Piskel などでシートを手直ししたあと",
    },
    "original": {
        "kind": "select", "cli": "--original",
        "lead": "直す前のシートも使い、直したドットに印を付けた画像も作る",
        "care": "動きをまとめたシートのときは要る（ほかの動きのコマはここから使う）",
        "suits": "どこを直したか確かめたいとき。色の一覧の無い前の版の JSON",
    },
    "anim": {
        "kind": "select", "cli": "--anim",
        "lead": "動きをまとめたシートのとき、どの動きを直したか",
        "care": "ふつうは直したファイルの名前（<出力名>_walk.piskel など）から決める",
        "suits": "ファイルの名前から決められないとき",
    },
    "same_frames": {
        "kind": "select", "cli": "--same-frames",
        "lead": "同じコマを 2 回使う順番（1,2,3,2 など）で、直した結果が違うときの扱い",
        "care": "シートには再生する順に 1 コマずつ並ぶ。そのまま使うときは、違えば知らせる",
        "suits": "片方だけ直したとき（先に出てくるコマに合わせる）",
    },
    "fix_colors": {
        "kind": "check", "cli": "--fix-colors",
        "lead": "元のパレットに無い色をいちばん近い元の色に、半透明を透明か不透明にする",
        "care": "ふだんは切（直さずに知らせるだけ）。半透明は不透明さ 128 が境",
        "suits": "外のエディタで、うっかり別の色や半透明で塗ったとき",
    },
    # ---- 大きさをくらべる ----
    "compare": {
        "kind": "select", "cli": "compare",
        "lead": "変換した素材の余白を切り詰め、足元をそろえて同じ倍率で横に並べた画像を作る",
        "care": "絵は拡大・縮小しない。シートの PNG は、同じ名前の JSON もあると 1 コマ目だけ使う",
        "suits": "素材どうしの大きさ・線の太さがそろっているか確かめたいとき",
    },
    "compare_scale": {
        "kind": "value", "cli": "compare の --scale",
        "lead": (f"全体を何倍で表示するか（{_CMP['scale']['min']}〜{_CMP['scale']['max']}。"
                 f"既定 {_CMP['scale']['default']}）"),
        "care": "並べた絵の全部に同じ倍率をかける（素材ごとには変えない）",
        "suits": "小さな素材を見やすくしたいとき",
    },
    "compare_grid": {
        "kind": "value", "cli": "compare の --grid",
        "lead": (f"マス目の大きさ（ドット。{_CMP['grid']['min']}〜{_CMP['grid']['max']}。"
                 f"既定 {_CMP['grid']['default']}）"),
        "care": "横の線は地面の線から数える",
        "suits": "高さが何マス分か読みたいとき",
    },
}


def lines(entry: dict) -> list[list[str]]:
    """3 行（[見出し, 文] の組）。"""
    return [[LEAD_LABELS[entry["kind"]], entry["lead"]], [LINE_LABELS["care"], entry["care"]],
            [LINE_LABELS["suits"], entry["suits"]]]


def spec() -> dict:
    """ブラウザ版に埋め込む説明（項目ごとの 3 行と CLI のオプション）。"""
    return {"items": {k: {"lines": lines(v), "cli": v["cli"]} for k, v in ITEMS.items()}}


def cli_help(item: str, note: str = "") -> str:
    """CLI の --help の説明（1 行目の文のあとに、CLI だけの補足 note を足す）。"""
    text = ITEMS[item]["lead"]
    return (f"{text}。{note}" if note else text).replace("%", "%%")   # argparse は % を書式に使う
