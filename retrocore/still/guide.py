"""Still App の説明の文（ブラウザ版の「？」と CLI の --help で共通）。

項目（`convert.ITEMS`）と初めの設定（`convert.MODES`）ごとに、3 行の決まった形で書く:

- `lead`: 「オンにすると」（印を付ける項目）・「選ぶと」（選ぶ項目と初めの設定）・「入れると」（数を入れる項目）
- `care`: 「気を付けること」
- `suits`: 「向いている絵」

ブラウザ版は `convert.spec()` の `guide` から読み（tools/build_still_web.py が埋め込む）、CLI は `cli_help()` で
`lead` の文を --help に使う。出力（PNG・JSON）には関わらない。
"""

from __future__ import annotations

from .colors import MAX_COLORS, MIN_COLORS

# 1 行目の見出し（項目の種類ごと）
LEAD_LABELS = {"check": "オンにすると", "select": "選ぶと", "value": "入れると"}
LINE_LABELS = {"care": "気を付けること", "suits": "向いている絵"}

# 初めの設定（--mode）。1 行目の見出しは「選ぶと」
MODES = {
    "pc98": {
        "lead": "16 色・4096 色に丸める・640×400 までの、98 風のドット絵にそろえる",
        "care": "結果は元の絵の作風で決まる（98 らしさを足すのではない）",
        "suits": "AI に 98 風で描かせた絵。写真の 98 風は、写真の下書き＋16 色＋4096 色に丸める",
    },
    "modern": {
        "lead": "32 色・丸めない・1920×1080 まで・似た色をまとめる。今のドット絵の手直しの出発点に",
        "care": "元が 98 風の絵だと、98 風とほとんど変わらない",
        "suits": "AI に今風で描かせた絵",
    },
    "photo": {
        "lead": "向きを直し、横 320 マス・色の塊をまとめる・孤立したドットをそろえるで、塗り直しの下絵にする",
        "care": "幅 640 くらいだとドット絵らしく、1920 だと実写に近い（試しの機能）",
        "suits": "自分で撮った写真（部屋・建物など）",
    },
}

# 項目（工程の順。convert.ITEMS と同じ並び）。kind は 1 行目の見出しの種類、cli は CLI のオプション
ITEMS = {
    "orient": {
        "kind": "check", "cli": "--orient・--no-orient",
        "lead": "写真に記録された向き（EXIF）を見て、正しい向きに回してから読む",
        "care": "向きの記録が無い画像では何も変わらない",
        "suits": "スマホやカメラで撮った写真（写真の下書きでは初めから入）",
    },
    "crop": {
        "kind": "value", "cli": "--crop",
        "lead": "写真の一部だけを四角く切り抜いてから変換する（横のマス数と色数をその部分だけに使う）",
        "care": "切り抜く幅は仕上がりの横のマス数の 3 倍以上あると、写真の細かさが残りやすい",
        "suits": "写真の中の絵になる所や、灯籠・木など 1 つの物だけをドット絵にしたいとき",
    },
    "find_grid": {
        "kind": "select", "cli": "--grid・--width",
        "lead": "「マス目を探す」は AI のドットのマス目を自動で見つける。「横のマス数で分ける」は横を決まった数に分ける",
        "care": "細かいドットの絵ではマス目が見つからないことがある（そのときは横のマス数で分ける）",
        "suits": "マス目を探す＝マス目がはっきりした AI のドット絵。横のマス数＝写真・見つからない絵",
    },
    "width": {
        "kind": "value", "cli": "--width",
        "lead": "マス目を探さずに、横をこの数のマスに分ける（縦は縦横の比から）",
        "care": "「マス目を探す」のときは使わない。写真は 640 くらいでドット絵らしく、1920 だと実写に近い",
        "suits": "写真の下書き（初めは 320）、マス目が見つからない AI の絵",
    },
    "aspect": {
        "kind": "select", "cli": "--aspect",
        "lead": "拡大・縮小はせず、切り抜くだけでこの比率にする",
        "care": "切り落とした所は戻らない。マス目を探したときはマス単位で切るので、ちょうどの比にならないことがある",
        "suits": "16:9 は Godot の背景、16:10 は 98 の 640×400、数値で見出し画像（1200:630）なども",
    },
    "anchor": {
        "kind": "select", "cli": "--anchor",
        "lead": "切り抜くときにどこを残すか（横・縦それぞれ 0〜100 の%。50・50 は中央）",
        "care": "比率が「元のまま」のときは使わない",
        "suits": "上を残したい写真は縦 0〜20、足元を残したい絵は縦 100",
    },
    "max_size": {
        "kind": "value", "cli": "--max-size",
        "lead": "大きさ（ドット数）の上限。超えたら出力せずに、収まる横のマス数の候補を出す",
        "care": "縮めて収めることはしない（候補のボタンで選び直す）",
        "suits": "98 の 640×400 や、ゲームの画面の大きさに収めたいとき",
    },
    "smooth": {
        "kind": "select", "cli": "--smooth",
        "lead": "境目は残したまま、似た色の近所をならして色の塊にし、写真のムラを平らにする（強いほど塊が大きい）",
        "care": "AI の絵では 1 ドットの細い線が途切れることがある",
        "suits": "写真（写真の下書きでは初めから「中」）",
    },
    "colors": {
        "kind": "value", "cli": "--colors",
        "lead": f"パレットの色数の上限（{MIN_COLORS}〜{MAX_COLORS}）",
        "care": "上限なので、似た色をまとめたり 4096 色に丸めたりすると少なくなることがある",
        "suits": "98 風は 16、今風・写真は 32 から。細かい色の絵は 48〜128",
    },
    "four_bit": {
        "kind": "check", "cli": "--4bit・--no-4bit",
        "lead": "色を RGB 各 16 段（4096 色）の中から選び、98 らしい色にする",
        "care": "色みが少しずれ、重なって色数が減ることがある",
        "suits": "98 風にしたい絵・写真（98 風では初めから入）",
    },
    "keep_darkest": {
        "kind": "check", "cli": "--keep-darkest・--no-keep-darkest",
        "lead": "パレットの 1 色をいちばん暗い色にし、暗い線が中間の色に吸われて消えないようにする",
        "care": "1 色をその色に使うので、ほかに使える色が 1 つ減る",
        "suits": "黒っぽい輪郭や影のある絵（どの初めの設定でも入）",
    },
    "merge_similar": {
        "kind": "check", "cli": "--merge-similar・--no-merge-similar",
        "lead": "見た目でほぼ同じ色どうしをまとめ、AI のにじみの色を減らす",
        "care": "写真や色数が少ないときは、空などに要る段まで消えることがある",
        "suits": "AI に今風で描かせた絵、色数を多くしたとき（今風では初めから入）",
    },
    "dither": {
        "kind": "select", "cli": "--dither",
        "lead": "なめらかな所（空など）を、近い 2 色の決まった網目でつなぐ（新しい色は作らない）",
        "care": "平らな壁にも少し入ることがある。手直しはしにくくなる",
        "suits": "空などのある写真。2×2 は幅 640 くらいで 98 らしく、4×4 は 1280 以上でなめらか",
    },
    "tidy_dots": {
        "kind": "check", "cli": "--tidy-dots・--no-tidy-dots",
        "lead": "まわりと色の違う、散らばった 1 ドットの点を、まわりの色にそろえて減らす",
        "care": "わざと置いた 1 ドットの光が消えることがある",
        "suits": "にじみの点が多い AI の絵・写真（写真の下書きでは初めから入）",
    },
    "tidy_pattern": {
        "kind": "check", "cli": "--tidy-pattern",
        "lead": "AI の崩れたディザ（ばらばらの点）を、2 色の規則正しい網目に整える",
        "care": "写真ではほとんど効かない",
        "suits": "AI がディザ風に描いた絵",
    },
    "outline": {
        "kind": "check", "cli": "--outline",
        "lead": "明るさの差が大きい色の境目に、いちばん暗い色で 1 ドットの線を足す",
        "care": "線がガタつきやすい",
        "suits": "境目をはっきりさせたい写真",
    },
    "canvas": {
        "kind": "value", "cli": "--canvas",
        "lead": "絵を真ん中に置き、いちばん暗い色の余白を足してこの大きさにする",
        "care": "絵より小さい大きさは入れられない（そのときは止める）",
        "suits": "切らずに決まった大きさ（640×400 など）にそろえたいとき",
    },
    "clear": {
        "kind": "value", "cli": "--clear・--clear-color・--clear-corners",
        "lead": "指したドットとつながった同じ色（か、選んだ番号の色の全部）を透明にし、透明の PNG にする",
        "care": "形は見分けない。余白を足したときの四隅は余白の色で、暗い輪郭とつながると一緒に消える",
        "suits": "切り抜いた灯籠・木などの小物の周り（背景が 1〜2 色なら「四隅から」の 1 回で済む）",
    },
}


# 項目（初めの設定の値）ではないもの。ほかの絵と色をそろえる（CLI と画面のパレットの欄）
EXTRAS = {
    "palette": {
        "kind": "value", "cli": "--palette",
        "lead": "選んだパレットの色だけで描く（ファイルの順のまま、使わない色も残すので、ほかの絵と色の番号がそろう）",
        "care": "色を選ぶ・4096 色に丸める・似た色をまとめるはしない。輪郭の線と余白は、パレットのいちばん暗い色",
        "suits": "背景どうし・背景とキャラの色をそろえたいとき。前に保存したパレット（.hex・.gpl）か、色の見本の .png",
    },
    "save_palette": {
        "kind": "value", "cli": "--save-palette",
        "lead": "結果の色を、PNG の番号の順のままパレットのファイル（.gpl・.hex）に保存する",
        "care": "並べ替えないので、読み直すと同じ番号になる。Aseprite・Pixelorama でも読める",
        "suits": "1 枚目の色を、2 枚目からの絵に使いたいとき",
    },
}


# 色を入れ替えて動かす（`animate.py`。CLI の `animate`、画面の「色を入れ替えて動かす（GIF）」）。変換の項目ではない
ANIMATE = {
    "animate": {
        "kind": "value", "cli": "animate",
        "lead": "選んだ場所の色だけを一定の間隔で入れ替え、GIF アニメで保存する（ドットは動かない）",
        "care": "新しい色は作らない。2 つの効果が同じドットを動かすときは止める（4 つまで）",
        "suits": "夜景の窓の瞬き・波のきらめき・滝の流れ・炎の揺らめきなど、小さな動き",
    },
    "blink": {
        "kind": "select", "cli": "--effect \"点滅 5,1 …\"",
        "lead": "場所の中の「並びの最初の色」のドットだけが、並びの色を順に見せる",
        "care": "ほかの色のドットは変わらない。長さ 6,1 なら「6 回点いて 1 回消える」",
        "suits": "夜景の窓の明かり・波のきらめき・星の瞬き",
    },
    "cycle": {
        "kind": "select", "cli": "--effect \"回す 8,9,10,11 …\"",
        "lead": "場所の中の並びの色のドットが全部、1 回ごとに並びの次の色に入れ替わる",
        "care": "1 色で平らな所は回しても流れない（先に何段かの色を描いておく）",
        "suits": "滝・炎・川（暗い色から明るい色まで何段かある所）",
    },
    "stagger": {
        "kind": "check", "cli": "ずらす（stagger）・種（seed）",
        "lead": "つながった同じ色の塊ごとに始まりをずらし、窓が 1 つずつばらばらに瞬く",
        "care": "ずれ方は塊の位置と種で決まる（毎回同じ。種を変えると並びが変わる）",
        "suits": "夜景の窓・波のきらめき（点滅のときだけ）",
    },
    "rects": {
        "kind": "value", "cli": "四角（rect） X,Y,幅,高さ",
        "lead": "動かす場所を四角（X,Y,幅,高さ。ドットの単位）で選ぶ。画面は絵の上をドラッグ",
        "care": "四角を描かなければ絵の全体。場所の外の同じ色は動かない",
        "suits": "窓のある建物だけ・滝の流れる所だけを動かしたいとき",
    },
    "colors": {
        "kind": "value", "cli": "色（colors） 5,1",
        "lead": "パレットの色の四角をクリックした順に、色の並びになる（2 つ以上）",
        "care": "点滅は最初の色のドットが動く。回すは並びのどの色のドットも動く",
        "suits": "点滅＝明かりの色と壁の色。回す＝暗い色から明るい色への段",
    },
    "timing": {
        "kind": "value", "cli": "時間（ms）・長さ（len）",
        "lead": "時間は 1 回の入れ替えのミリ秒（10 単位）。長さは色ごとに何回分見せるか",
        "care": "全部の効果が 1 周してそろうまでが GIF の長さ。240 コマを超えると作らない",
        "suits": "瞬き＝150・長さ 6,1。流れ＝100 前後で全部 1",
    },
}


def lines(entry: dict, lead_label: str) -> list[list[str]]:
    """3 行（[見出し, 文] の組）。"""
    return [[lead_label, entry["lead"]], [LINE_LABELS["care"], entry["care"]], [LINE_LABELS["suits"], entry["suits"]]]


def spec() -> dict:
    """ブラウザ版に埋め込む説明（項目・初めの設定ごとの 3 行と CLI のオプション）。"""
    return {"modes": {k: {"lines": lines(v, LEAD_LABELS["select"])} for k, v in MODES.items()},
            "mode_order": list(MODES),   # 埋め込む JSON はキーを並べ替えるので、並びは別に持つ
            "items": {k: {"lines": lines(v, LEAD_LABELS[v["kind"]]), "cli": v["cli"]} for k, v in ITEMS.items()},
            "extras": {k: {"lines": lines(v, LEAD_LABELS[v["kind"]]), "cli": v["cli"]} for k, v in EXTRAS.items()},
            "animate": {k: {"lines": lines(v, LEAD_LABELS[v["kind"]]), "cli": v["cli"]} for k, v in ANIMATE.items()}}


def cli_help(item: str, note: str = "") -> str:
    """CLI の --help の説明（1 行目の文のあとに、CLI だけの補足 note を足す）。"""
    text = ITEMS[item]["lead"]
    return (f"{text}。{note}" if note else text).replace("%", "%%")   # argparse は % を書式に使う


def extra_help(item: str, note: str = "") -> str:
    """CLI の --help の説明（項目でないもの。`EXTRAS`）。"""
    text = EXTRAS[item]["lead"]
    return (f"{text}。{note}" if note else text).replace("%", "%%")


def animate_help(item: str, note: str = "") -> str:
    """CLI の animate の --help の説明（`ANIMATE`）。"""
    text = ANIMATE[item]["lead"]
    return (f"{text}。{note}" if note else text).replace("%", "%%")


def mode_help(mode: str) -> str:
    """CLI の --mode の説明に使う、初めの設定の 1 行目の文。"""
    return MODES[mode]["lead"].replace("%", "%%")
