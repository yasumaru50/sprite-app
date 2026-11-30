"""選んだ色を透明にする（Still App。`--clear X,Y`・`--clear-color 番号`・`--clear-corners`、画面の「選んだ色を透明にする」）。

写真の一部を四角く切り抜いて（`--crop`）ドット絵にした物（灯籠・木など）の周りを透明にして、透明の PNG で保存する
（ゲームの小物・素材パック・ほかの絵に重ねる用）。どこを透明にするかは利用者が選ぶ。アプリが物の形を見分けることはしない。

- 変換の工程のいちばん最後（余白 `canvas` の後）。数は出力のドットの位置（余白も含む。ドットの単位。左上が 0,0）
- 選び方は 3 つで、どれも何度でも・組み合わせて使える。当てる順は 四隅から → つながった所 → その色を全部
  - つながった所（`points`）: そのドットと同じ色で、上下左右でつながった所（ペイントの塗りつぶしと同じ考え方）
  - その色を全部（`colors`）: パレットの番号の色のドットを全部
  - 四隅から（`corners`）: 4 つの角のドットを「つながった所」で指したのと同じ（角が同じ塊なら 1 回分）
- 透明は色を作ることではない: パレットの終わりに透明の番号を 1 つ足し、PNG の tRNS で透明にする（今の色の番号は変えない。
  透明にして使われなくなった色もパレットに残す）。パレットが 256 色でいっぱいのときは止める
- 指した所が絵の外・すでに透明・パレットに無い番号のときは警告して飛ばす（止めない）。全部のドットが透明になるときは止める
- つながりは NumPy だけで探す（模様を整えると同じ `pattern.label_regions`。横の連なりをまとめる形なので、
  `animate.label_blobs`（ドットごとに番号を伝え合う形）より、細長くうねった塊で速い。640×400 のじゃばらの形で 0.01 秒と 2.3 秒）
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

MAX_VALUE = 1_000_000          # 位置の数の上限（読み違いで途方もない数が来たときに止める）
MAX_PALETTE = 256              # PNG のパレットの上限（透明の番号を足すので、色は 255 色まで）
_KEYS = ("points", "colors", "corners")
_SEP = r"\s*[,，、]\s*"


class ClearError(ValueError):
    """透明にできないので止めるとき（利用者向けの日本語）。"""


@dataclass(frozen=True)
class Clear:
    """透明にする所の指定。`points` は (X, Y) の並び、`colors` はパレットの番号の並び（どちらも書いた順）。"""
    points: tuple[tuple[int, int], ...] = ()
    colors: tuple[int, ...] = ()
    corners: bool = False

    def to_json(self) -> dict:
        return {"points": [list(p) for p in self.points], "colors": list(self.colors), "corners": self.corners}


def _int(value, what: str) -> int:
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError
        value = int(value)
    s = str(value).strip()
    body = s[1:] if s.startswith("-") else s
    if not body.isdigit() or not body.isascii():
        raise ValueError
    n = int(s)
    if abs(n) > MAX_VALUE:
        raise ValueError(f"{what}の数は {MAX_VALUE} までにしてください（いまは {n}）")
    return n


def parse_point(value) -> tuple[int, int]:
    """'5,40'・[5, 40] を (X, Y) にする（ドットの単位の整数。絵の外かどうかは当てるときに確かめる）。"""
    parts = re.split(_SEP, value.strip()) if isinstance(value, str) else list(value) if isinstance(value, (list, tuple)) else [value]
    try:
        if len(parts) != 2:
            raise ValueError
        return _int(parts[0], "透明にする位置"), _int(parts[1], "透明にする位置")
    except ValueError as e:
        if str(e):
            raise
        raise ValueError(f"透明にする位置（--clear）は X,Y をドットの単位の整数で指定してください（例 0,0。いまは「{value}」）") from None


def parse_color(value) -> int:
    """パレットの番号（0〜255）。"""
    try:
        n = _int(value, "透明にする色の番号")
    except ValueError:
        n = -1
    if not 0 <= n < MAX_PALETTE:
        raise ValueError(f"透明にする色（--clear-color）はパレットの番号（0〜{MAX_PALETTE - 1} の整数）で指定してください（いまは「{value}」）")
    return n


def parse_clear(value) -> Clear | None:
    """{"points": [[0, 0], …], "colors": [3], "corners": true} を `Clear` にする。None・空は None（使わない）。"""
    if value is None or isinstance(value, Clear):
        return None if isinstance(value, Clear) and not (value.points or value.colors or value.corners) else value
    if not isinstance(value, dict):
        raise ValueError(f"透明にする所（clear）は {{\"points\": [[X, Y], …], \"colors\": [番号, …], \"corners\": true}} "
                         f"の形で指定してください（いまは「{value}」）")
    extra = set(value) - set(_KEYS)
    if extra:
        raise ValueError(f"透明にする所（clear）に知らない値があります: {', '.join(sorted(map(str, extra)))}")
    points, colors = value.get("points") or [], value.get("colors") or []
    if not isinstance(points, (list, tuple)) or not isinstance(colors, (list, tuple)):
        raise ValueError("透明にする所（clear）の points・colors は並び（[…]）で指定してください")
    corners = value.get("corners") or False
    if not isinstance(corners, bool):
        raise ValueError(f"透明にする所（clear）の corners は true か false で指定してください（いまは「{corners}」）")
    c = Clear(tuple(parse_point(p) for p in points), tuple(parse_color(n) for n in colors), corners)
    return c if (c.points or c.colors or c.corners) else None


@dataclass
class Cleared:
    """透明にした結果。`index` の透明のドットは `transparent`（= 元のパレットの色数）。"""
    index: np.ndarray
    transparent: int
    count: int                                   # 透明にしたドットの数
    corners: int | None = None                   # 四隅から透明にしたドットの数（使わないときは None）
    points: list[dict] = field(default_factory=list)
    colors: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    mask: np.ndarray | None = None               # 透明にしたドット（H×W の bool）

    def describe(self, palette: np.ndarray) -> dict:
        """JSON の `clear`（透明の番号・透明にしたドットの数・指した位置と番号ごとの数）。"""
        out = {"index": self.transparent, "cleared": self.count}
        if self.corners is not None:
            out["corners"] = {"cleared": self.corners}
        if self.points:
            out["points"] = self.points
        if self.colors:
            out["colors"] = [{**c, **({"hex": "#{:02X}{:02X}{:02X}".format(*(int(v) for v in palette[c["index"]]))}
                                      if c["index"] < len(palette) else {})} for c in self.colors]
        return out


def clear_dots(index: np.ndarray, colors: int, clear: Clear) -> Cleared:
    """パレットの番号の絵（H×W）の、選んだ所を透明の番号（`colors`。パレットの終わりに足す番号）にする。"""
    if colors + 1 > MAX_PALETTE:
        raise ClearError(f"パレットが {colors} 色でいっぱいなので、透明の番号を足せません（PNG のパレットは {MAX_PALETTE} まで）。"
                         f"色数を {MAX_PALETTE - 1} 色以下にして変換し直してください")
    from .pattern import label_regions   # つながった同じ色の塊（NumPy だけ。32 ビットでも動く）
    idx = np.asarray(index)
    h, w = idx.shape
    mask = np.zeros((h, w), bool)
    labels = None
    warnings: list[str] = []

    def fill(x: int, y: int) -> int:
        nonlocal labels
        if labels is None:
            labels = label_regions(idx, np.ones((h, w), bool))
        region = (labels == labels[y, x]) & ~mask
        mask[region] = True
        return int(np.count_nonzero(region))

    corners = None
    if clear.corners:
        corners = 0
        for x, y in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if not mask[y, x]:   # 角が同じ塊なら 1 回分（2 回目は数えない・警告しない）
                corners += fill(x, y)
    points = []
    for x, y in clear.points:
        if not (0 <= x < w and 0 <= y < h):
            warnings.append(f"透明にする位置 {x},{y} は絵（{w}×{h} ドット。0,0〜{w - 1},{h - 1}）の外なので飛ばしました")
            points.append({"at": [x, y], "cleared": 0, "skipped": "outside"})
        elif mask[y, x]:
            warnings.append(f"透明にする位置 {x},{y} はすでに透明なので飛ばしました")
            points.append({"at": [x, y], "cleared": 0, "skipped": "already"})
        else:
            points.append({"at": [x, y], "color": int(idx[y, x]), "cleared": fill(x, y)})
    col_list = []
    for c in clear.colors:
        if c >= colors:
            warnings.append(f"透明にする色 {c} 番はパレットにありません（0〜{colors - 1} 番）ので飛ばしました")
            col_list.append({"index": c, "cleared": 0, "skipped": "outside"})
            continue
        same = idx == c
        region = same & ~mask
        n = int(np.count_nonzero(region))
        if n == 0:
            why = "すでに透明な" if same.any() else "絵の中で使われていない"
            warnings.append(f"透明にする色 {c} 番は{why}ので飛ばしました")
            col_list.append({"index": c, "cleared": 0, "skipped": "already" if same.any() else "unused"})
            continue
        mask[region] = True
        col_list.append({"index": c, "cleared": n})
    count = int(np.count_nonzero(mask))
    if count == h * w:
        raise ClearError(f"全部のドット（{w}×{h}）が透明になるので、出力しませんでした。透明にする所を減らしてください")
    if count == 0:
        warnings.append("透明にしたドットはありません（PNG には透明の番号だけを足しました）")
    out = np.where(mask, np.uint8(colors), idx).astype(np.uint8)
    return Cleared(out, colors, count, corners, points, col_list, warnings, mask)
