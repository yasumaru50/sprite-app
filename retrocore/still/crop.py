"""写真の一部だけを四角く切り抜いてから変換する（Still App。`--crop X,Y,幅,高さ`）。

写真や絵の中の「絵になる部分」や 1 つの物（灯籠・木など）だけをドット絵にする。横のマス数と色数を切り抜いた部分だけに
使えるので、細かさと色の段が増える。

- 数は元の画像の画素（写真の向きを直すときは、直した後の座標）。整数だけ
- 切り抜くのは工程のいちばん初め（読み込み・向きの直しの直後。マス目を探す・縮める・`--aspect` の前）。
  `--width` は切り抜いた部分に効き、`--aspect` は切り抜いた四角をさらに比率に合わせて切る（`--anchor` もその中での位置）
- 画像からはみ出す四角・幅や高さが 0 以下は、黙って直さずにエラーで止める
- 形に沿った切り抜き（周りを透明にする）はしない
"""

from __future__ import annotations

import re

MAX_VALUE = 1_000_000   # 数の上限（読み違いで途方もない数が来たときに止める）
_NONE = ("", "none", "off")


def parse_crop(value) -> tuple[int, int, int, int] | None:
    """'10,20,300,200'・[10, 20, 300, 200] を (X, Y, 幅, 高さ) にする。None・'' は None（切り抜かない）。

    幅・高さが 0 以下、X・Y が負の数のときは ValueError（画像の大きさとの比べは `check_box()`）。
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text.lower() in _NONE:
            return None
        parts = re.split(r"\s*[,，、]\s*", text)
    elif isinstance(value, (list, tuple)):
        parts = list(value)
    else:
        parts = [value]
    try:
        if len(parts) != 4 or any(isinstance(p, bool) for p in parts):
            raise ValueError
        nums = []
        for p in parts:
            if isinstance(p, float) and not p.is_integer():
                raise ValueError
            s = str(int(p)) if isinstance(p, (int, float)) else str(p).strip()
            body = s[1:] if s.startswith("-") else s
            if not body.isdigit() or not body.isascii():
                raise ValueError
            nums.append(int(s))
    except (ValueError, TypeError):
        raise ValueError(f"切り抜く範囲（--crop）は X,Y,幅,高さ を整数（元の画像の画素）で指定してください"
                         f"（例 120,40,600,400。いまは「{value}」）") from None
    x, y, w, h = nums
    if w <= 0 or h <= 0:
        raise ValueError(f"切り抜く範囲（--crop）の幅と高さは 1 以上にしてください（いまは 幅 {w}・高さ {h}）")
    if x < 0 or y < 0:
        raise ValueError(f"切り抜く範囲（--crop）の X・Y は 0 以上にしてください（いまは X {x}・Y {y}。"
                         "画像の左上が 0,0 です）")
    if max(nums) > MAX_VALUE:
        raise ValueError(f"切り抜く範囲（--crop）の数は {MAX_VALUE} までにしてください（いまは {x},{y},{w},{h}）")
    return x, y, w, h


def overflow_message(rect: tuple[int, int, int, int], width: int, height: int) -> str | None:
    """四角が画像（width × height）からはみ出すときの説明（はみ出さなければ None）。"""
    x, y, w, h = rect
    if x + w <= width and y + h <= height:
        return None
    over = []
    if x + w > width:
        over.append(f"右に {x + w - width}px（X＋幅 は {width} まで）")
    if y + h > height:
        over.append(f"下に {y + h - height}px（Y＋高さ は {height} まで）")
    return (f"切り抜く範囲（X {x}・Y {y}・幅 {w}・高さ {h}）が、画像（{width}×{height}px）から"
            f"{'・'.join(over)}はみ出しています。範囲を画像の中に収めてください。")


def box(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """(X, Y, 幅, 高さ) を (x0, y0, x1, y1)（右・下は含まない）にする。"""
    x, y, w, h = rect
    return x, y, x + w, y + h


def describe(rect: tuple[int, int, int, int]) -> dict:
    """JSON の `crop`（入れた四角と、その範囲 box。どちらも元の画像の画素）。"""
    x, y, w, h = rect
    return {"rect": [x, y, w, h], "box": [x, y, x + w, y + h]}
