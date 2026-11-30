"""色を入れ替えて動かす（Still App。`python -m apps.still animate`、画面の「色を入れ替えて動かす（GIF）」）。

変換したあとの 1 枚絵の、利用者が選んだ場所の色だけを一定の間隔で入れ替えて、GIF アニメにする（昔のパソコンの
パレットアニメの考え方）。夜景の窓の瞬き・波のきらめき・滝の流れ・炎の揺らめきのような、小さな動きに使う。
ドットは動かさず、色の番号だけを入れ替える。変換の工程には手を入れない（変換し直さない）。

    from retrocore.still.animate import animate_bytes
    out = animate_bytes(png_bytes, "夜景.png", {"effects": [
        {"mode": "blink", "colors": [5, 1], "lengths": [6, 1], "ms": 150, "rects": [[10, 20, 80, 30]], "stagger": True},
        {"mode": "cycle", "colors": [8, 9, 10, 11], "ms": 100, "rects": [[100, 0, 20, 90]]}]})
    out["gif"], out["json"]

決まりごと:
- 色の番号: 入力の PNG がインデックスカラーなら PNG のパレットの順（PLTE をそのまま読む。使っていない番号もある）。
  そうでなければ、使っている色を Still と同じ暗い順（`colors.dark_order`）に並べて 0 番から付ける。256 色を超えたら止める
- 透明・半透明は Sprite の GIF の書き出し（`retrocore.sprite.motion.gif.make_gif`）の決まりどおり（α 128 を境に透明か不透明。
  半透明があれば make_gif が警告する）。インデックスカラーでないときは、α が 128 より小さいドットは色の番号を持たない（動かない）
- 効果は 4 つまで。場所（四角。ドットの単位。省けば絵の全体）・色の並び（番号 2 つ以上、重ならない）・動き方・時間・長さ
  - 点滅（blink）: 場所の中の「並びの最初の色」のドットだけが、並びの色を順に見せる。ずらす（stagger）が入なら、
    上下左右でつながった同じ色の塊ごとに始まりをずらす（塊の左上のドットの位置と種から決まる計算。乱数は使わない）
  - 回す（cycle）: 場所の中の、並びのどれかの色のドットが全部、1 回ごとに並びの次の色に入れ替わる（向きは順・逆）。
    長さの k 番目（0 から）は、k 回入れ替えた絵を何回分見せるか
- 時間は 10 ミリ秒単位（GIF の単位）。コマはどれかの効果が入れ替わる時刻ごとで、すべての効果がちょうど 1 周してそろう所まで。
  240 コマを超えたら止める（時間をそろえるよう案内する）
- 新しい色は作らない（GIF の色はすべて入力のパレットの色）。2 つの効果が同じドットを動かすときは止める
- 並びの色が場所の中に無い・回すで場所の中に並びの色が 1 色しか無いときは、警告して作る。場所の外にも並びの色があることは数えるだけ
- 32 ビット（Pyodide）でも動くように、`np.bincount` などは使わない（塊は NumPy だけの番号の伝え合いで探す）
"""

from __future__ import annotations

import base64
import io
import json
import math
import re
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from ..sprite.motion.gif import make_gif
from . import colors as colors_mod

APP = "still-animate"
FORMAT_VERSION = 1
MAX_EFFECTS = 4
MAX_FRAMES = 240
MAX_COLORS = 256
MIN_SCALE, MAX_SCALE, DEFAULT_SCALE = 1, 4, 1
TICK_MS = 10                 # GIF の時間の単位
MAX_MS = 60_000              # 1 回の入れ替えの最大
MAX_LENGTH = 100             # 長さ（回数）の最大
MAX_SEED = 2 ** 31 - 1
DEFAULT_MS = 150
MODES = ("blink", "cycle")
MODE_LABELS = {"blink": "点滅", "cycle": "回す"}
DIRECTIONS = ("forward", "backward")
DIRECTION_LABELS = {"forward": "順", "backward": "逆"}


class AnimateError(ValueError):
    """作れないとき（日本語の文。画面と CLI にそのまま出す）。"""


# ---- 入力の絵 ----

@dataclass
class Picture:
    """色の番号の絵。`index` は H×W（-1 は色の番号を持たない透明のドット）、`palette` は k×4（RGBA）。"""
    index: np.ndarray
    palette: np.ndarray
    base: np.ndarray             # H×W×4 の元の絵（動かないドットはこのまま GIF に渡す）
    indexed: bool                # 入力がインデックスカラーの PNG だったか

    @property
    def size(self) -> tuple[int, int]:
        return int(self.index.shape[1]), int(self.index.shape[0])

    def counts(self) -> list[int]:
        """番号ごとのドット数（np.bincount を使わずに数える）。"""
        flat = self.index[self.index >= 0]
        out = [0] * len(self.palette)
        if flat.size:
            vals, cnt = np.unique(flat, return_counts=True)
            for v, c in zip(vals.tolist(), cnt.tolist()):
                out[int(v)] = int(c)
        return out


def _png_palette(data: bytes) -> tuple[np.ndarray, np.ndarray] | None:
    """インデックスカラーの PNG なら、PLTE の色（k×3）と tRNS の α（k）。そうでなければ None。

    Pillow の版で getpalette() の長さが変わらないように、チャンクを自分で読む。"""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos, color_type, plte, trns = 8, None, None, b""
    while pos + 8 <= len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            color_type = body[9]
        elif kind == b"PLTE":
            plte = body
        elif kind == b"tRNS":
            trns = body
        elif kind == b"IEND":
            break
        pos += 12 + n
    if color_type != 3 or plte is None:
        return None
    rgb = np.frombuffer(plte, np.uint8)[: len(plte) // 3 * 3].reshape(-1, 3)
    alpha = np.full(len(rgb), 255, np.uint8)
    t = np.frombuffer(trns, np.uint8)[: len(rgb)]
    alpha[: len(t)] = t
    return rgb, alpha


def read_picture(data: bytes) -> Picture:
    """PNG などのバイト列から、色の番号の絵を作る。"""
    data = bytes(data)
    pal = _png_palette(data)
    with Image.open(io.BytesIO(data)) as img:
        img.load()
        if pal is not None and img.mode == "P":
            index = np.array(img, dtype=np.uint8).astype(np.int16)
            rgb, alpha = pal
            if index.size and int(index.max()) >= len(rgb):
                raise AnimateError("PNG のパレットに無い番号のドットがあります（壊れた PNG かもしれません）")
            palette = np.concatenate([rgb, alpha[:, None]], axis=1).astype(np.uint8)
            base = palette[index.astype(np.intp)]
            return Picture(index, palette, base, True)
        from ..sprite.image import to_rgba
        rgba = to_rgba(img)
    opaque = rgba[..., 3] >= 128          # make_gif と同じ境目（α 128 以上は不透明）
    keys = ((rgba[..., 0].astype(np.int64) << 16) | (rgba[..., 1].astype(np.int64) << 8) | rgba[..., 2].astype(np.int64))
    used, inv = np.unique(keys[opaque], return_inverse=True)
    if len(used) > MAX_COLORS:
        raise AnimateError(f"色が {len(used)} 色あります。色を入れ替えて動かせるのは {MAX_COLORS} 色までの絵です"
                           "（Still で変換した PNG か、色数を減らした絵にしてください）")
    cols = np.stack([(used >> 16) & 255, (used >> 8) & 255, used & 255], axis=1).astype(np.uint8)
    order = colors_mod.dark_order(cols)                  # Still と同じ暗い順
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    index = np.full(keys.shape, -1, np.int16)
    index[opaque] = rank[inv.reshape(-1)].astype(np.int16)
    palette = np.concatenate([cols[order], np.full((len(order), 1), 255, np.uint8)], axis=1)
    return Picture(index, palette, np.ascontiguousarray(rgba, np.uint8), False)


# ---- 効果の読み方 ----

def _int(value, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        raise AnimateError(f"{name}は {lo}〜{hi} の整数で指定してください: {value}")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*-?\d+\s*", value):
        value = int(value)
    if not isinstance(value, (int, np.integer)) or not lo <= int(value) <= hi:
        raise AnimateError(f"{name}は {lo}〜{hi} の整数で指定してください: {value}")
    return int(value)


def _int_list(value, name: str) -> list:
    if isinstance(value, str):
        value = [p for p in re.split(r"\s*[,，、]\s*", value.strip()) if p != ""]
    if not isinstance(value, (list, tuple)):
        raise AnimateError(f"{name}は数を「,」で区切って並べてください: {value}")
    return list(value)


def parse_rect(value, n: int | None = None) -> list[int]:
    """'10,20,80,30'・[10, 20, 80, 30] を [X, Y, 幅, 高さ]（ドットの単位）にする。"""
    where = "四角" if n is None else f"効果 {n} の四角"
    parts = _int_list(value, where)
    if len(parts) != 4:
        raise AnimateError(f"{where}は X,Y,幅,高さ の 4 つの整数（ドットの単位）で指定してください: {value}")
    x, y = (_int(p, f"{where}の X・Y ", 0, 100_000) for p in parts[:2])
    w, h = (_int(p, f"{where}の幅・高さ", 1, 100_000) for p in parts[2:])
    return [x, y, w, h]


@dataclass
class Effect:
    mode: str
    colors: list[int]
    ms: int = DEFAULT_MS
    lengths: list[int] = field(default_factory=list)
    rects: list[list[int]] = field(default_factory=list)
    direction: str = "forward"
    stagger: bool = False
    seed: int = 0

    def to_json(self) -> dict:
        d = {"mode": self.mode, "colors": list(self.colors), "ms": self.ms, "lengths": list(self.lengths),
             "rects": [list(r) for r in self.rects]}
        if self.mode == "cycle":
            d["direction"] = self.direction
        else:
            d["stagger"] = self.stagger
            if self.stagger:
                d["seed"] = self.seed
        return d

    @property
    def steps(self) -> int:
        return sum(self.lengths)

    @property
    def period_ms(self) -> int:
        return self.ms * self.steps


_EFFECT_KEYS = {"mode", "colors", "ms", "lengths", "rects", "direction", "stagger", "seed"}
_INFO_KEYS = {"moving", "in_area", "outside", "period_ms", "blobs"}   # 出力の JSON の数（読むときは使わない）


def effect_from_dict(d: dict, n: int = 1) -> Effect:
    """JSON の効果（`Effect.to_json()` の形）を読む。足りない値は既定。"""
    if not isinstance(d, dict):
        raise AnimateError(f"効果 {n} は {{\"mode\": \"blink\", \"colors\": [5, 1]}} のような形で書いてください")
    unknown = sorted(set(d) - _EFFECT_KEYS - _INFO_KEYS)
    if unknown:
        raise AnimateError(f"効果 {n} に知らない項目があります: {', '.join(unknown)}")
    mode = {"点滅": "blink", "回す": "cycle"}.get(d.get("mode"), d.get("mode"))
    if mode not in MODES:
        raise AnimateError(f"効果 {n} の動き方は blink（点滅）か cycle（回す）にしてください: {d.get('mode')}")
    cols = [_int(c, f"効果 {n} の色の番号", 0, MAX_COLORS - 1) for c in _int_list(d.get("colors", []), f"効果 {n} の色の並び")]
    if len(cols) < 2:
        raise AnimateError(f"効果 {n} の色の並びは、パレットの番号を 2 つ以上にしてください（例 5,1）")
    if len(set(cols)) != len(cols):
        raise AnimateError(f"効果 {n} の色の並びに同じ番号が 2 回あります: {','.join(map(str, cols))}")
    ms = _int(d.get("ms", DEFAULT_MS), f"効果 {n} の時間（ミリ秒）", TICK_MS, MAX_MS)
    if ms % TICK_MS:
        raise AnimateError(f"効果 {n} の時間は 10 ミリ秒単位で指定してください（GIF の単位）: {ms}")
    lengths = d.get("lengths")
    if lengths in (None, "", []):
        lengths = [1] * len(cols)
    lengths = [_int(v, f"効果 {n} の長さ", 1, MAX_LENGTH) for v in _int_list(lengths, f"効果 {n} の長さ")]
    if len(lengths) != len(cols):
        raise AnimateError(f"効果 {n} の長さの数（{len(lengths)}）を、色の並びの数（{len(cols)}）と同じにしてください")
    rects_in = d.get("rects") or []
    if not isinstance(rects_in, (list, tuple)):
        raise AnimateError(f"効果 {n} の四角は [[X, Y, 幅, 高さ], …] の形で書いてください")
    rects = [parse_rect(r, n) for r in rects_in]
    direction = {"順": "forward", "逆": "backward"}.get(d.get("direction", "forward"), d.get("direction", "forward"))
    if direction not in DIRECTIONS:
        raise AnimateError(f"効果 {n} の向きは forward（順）か backward（逆）にしてください: {d.get('direction')}")
    stagger = d.get("stagger", False)
    if not isinstance(stagger, bool):
        raise AnimateError(f"効果 {n} のずらすは true か false で書いてください: {stagger}")
    if stagger and mode != "blink":
        raise AnimateError(f"効果 {n}: ずらすは点滅のときだけ使えます")
    seed = _int(d.get("seed", 0), f"効果 {n} のずらしの種", 0, MAX_SEED)
    return Effect(mode, cols, ms, lengths, rects, direction if mode == "cycle" else "forward", stagger, seed)


# CLI の 1 行の書き方（日本語と英字のキー）
_WORDS = {
    "点滅": ("mode", "blink"), "blink": ("mode", "blink"), "回す": ("mode", "cycle"), "cycle": ("mode", "cycle"),
    "ずらす": ("stagger", True), "stagger": ("stagger", True),
    "順": ("direction", "forward"), "forward": ("direction", "forward"),
    "逆": ("direction", "backward"), "reverse": ("direction", "backward"), "backward": ("direction", "backward"),
}
_KEYS = {"色": "colors", "colors": "colors", "長さ": "lengths", "len": "lengths", "lengths": "lengths",
         "時間": "ms", "ms": "ms", "四角": "rect", "rect": "rect", "種": "seed", "seed": "seed"}


def parse_effect_text(text: str, n: int = 1) -> dict:
    """CLI の --effect の 1 行を、JSON の効果の形の辞書にする。

    例: "点滅 5,1 長さ 6,1 時間 150 四角 10,20,80,30 ずらす"・"cycle 8,9,10,11 ms 100 rect 0,0,20,90 reverse"
    動き方のすぐ後の数の並びは色の並び。四角は何度でも書ける。
    """
    tokens = str(text).split()
    d: dict = {}
    rects: list = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        low = t.lower()
        if low in _WORDS or t in _WORDS:
            k, v = _WORDS.get(low, _WORDS.get(t))
            d[k] = v
            i += 1
            continue
        key = _KEYS.get(low, _KEYS.get(t))
        if key is not None:
            if i + 1 >= len(tokens):
                raise AnimateError(f"効果 {n}: 「{t}」の後に数がありません")
            if key == "rect":
                rects.append(tokens[i + 1])
            else:
                d[key] = tokens[i + 1]
            i += 2
            continue
        if re.fullmatch(r"[\d,，、]+", t) and "colors" not in d and "mode" in d:
            d["colors"] = t
            i += 1
            continue
        raise AnimateError(f"効果 {n}: 「{t}」が読めません（書き方の例: 点滅 5,1 長さ 6,1 時間 150 四角 10,20,80,30 ずらす）")
    if "mode" not in d:
        raise AnimateError(f"効果 {n}: 動き方（点滅・回す、blink・cycle）を書いてください")
    if rects:
        d["rects"] = rects
    return d


@dataclass
class AnimateSettings:
    effects: list[Effect]
    scale: int = DEFAULT_SCALE

    @classmethod
    def from_dict(cls, values: dict) -> "AnimateSettings":
        if not isinstance(values, dict):
            raise AnimateError("設定は {\"effects\": [...], \"scale\": 1} の形で書いてください")
        effects = values.get("effects", [])
        if not isinstance(effects, list):
            raise AnimateError("effects は効果の並び（[...]）で書いてください")
        if not effects:
            raise AnimateError("効果が 1 つもありません（点滅か回すを 1 つ以上足してください）")
        if len(effects) > MAX_EFFECTS:
            raise AnimateError(f"効果は 1 つの絵に {MAX_EFFECTS} つまでです（{len(effects)} つあります）")
        scale = _int(values.get("scale", DEFAULT_SCALE), "GIF の拡大", MIN_SCALE, MAX_SCALE)
        return cls([e if isinstance(e, Effect) else effect_from_dict(e, i + 1) for i, e in enumerate(effects)], scale)

    def to_json(self) -> dict:
        return {"app": APP, "version": FORMAT_VERSION, "effects": [e.to_json() for e in self.effects], "scale": self.scale}


def settings_text(settings: AnimateSettings) -> str:
    """効果の設定のファイルの中身（画面の「設定を保存」・CLI の --effects で読める）。"""
    return info_json_text(settings.to_json())


# ---- 塊（上下左右でつながった同じ色）。NumPy だけで探す ----

def label_blobs(index: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask の中で、上下左右でつながった同じ番号の塊ごとに、塊でいちばん小さい通し番号（y×幅＋x）を付ける。
    mask の外は -1。隣どうしで小さい番号を伝え合い、番号の飛ばし（lab[lab]）で早くそろえる。"""
    h, w = index.shape
    lab = np.where(mask, np.arange(h * w, dtype=np.intp).reshape(h, w), -1).astype(np.intp)
    if not mask.any():
        return lab
    same_x = mask[:, 1:] & mask[:, :-1] & (index[:, 1:] == index[:, :-1])
    same_y = mask[1:, :] & mask[:-1, :] & (index[1:, :] == index[:-1, :])
    flat_mask = mask.reshape(-1)
    while True:
        new = lab.copy()
        np.minimum(new[:, 1:], np.where(same_x, lab[:, :-1], new[:, 1:]), out=new[:, 1:])
        np.minimum(new[:, :-1], np.where(same_x, lab[:, 1:], new[:, :-1]), out=new[:, :-1])
        np.minimum(new[1:, :], np.where(same_y, lab[:-1, :], new[1:, :]), out=new[1:, :])
        np.minimum(new[:-1, :], np.where(same_y, lab[1:, :], new[:-1, :]), out=new[:-1, :])
        flat = new.reshape(-1)
        while True:   # 番号の飛ばし（指している先の番号に置き換える。番号は同じ塊のドットの通し番号なので崩れない）
            nxt = np.where(flat_mask, flat[np.where(flat_mask, flat, 0)], -1)
            if np.array_equal(nxt, flat):
                break
            flat = nxt
        new = flat.reshape(h, w)
        if np.array_equal(new, lab):
            return lab
        lab = new


def stagger_offsets(starts: np.ndarray, width: int, seed: int, steps: int) -> np.ndarray:
    """塊の左上のドットの通し番号から、始まりのずれ（0〜steps-1）を決める（32 ビットの整数のかき混ぜ。乱数は使わない）。"""
    s = np.asarray(starts, np.int64)
    x = (s % width).astype(np.uint32)
    y = (s // width).astype(np.uint32)
    with np.errstate(over="ignore"):
        h = (x * np.uint32(0x9E3779B1)) ^ (y * np.uint32(0x85EBCA77)) ^ np.uint32((seed * 0xC2B2AE3D) & 0xFFFFFFFF)
        h ^= h >> np.uint32(15)
        h *= np.uint32(0x2C1B3C6D)
        h ^= h >> np.uint32(12)
        h *= np.uint32(0x297A2D39)
        h ^= h >> np.uint32(15)
    return (h % np.uint32(steps)).astype(np.intp)


# ---- 組み立て ----

@dataclass
class Plan:
    """効果 1 つを絵に当てた結果（動かすドットと、コマごとの色の決め方）。"""
    effect: Effect
    moving: np.ndarray           # H×W の bool
    pos: np.ndarray              # 動かすドットの、並びの中の位置（回す）か、始まりのずれ（点滅）。動かすドットの数だけ
    present: list[int]           # 場所の中の、並びの色ごとのドット数
    outside: list[int]           # 場所の外の、並びの色ごとのドット数
    blobs: int = 0               # ずらしたときの塊の数

    def colors_at(self, t: int) -> np.ndarray:
        """t 回目（効果の時間の単位）の、動かすドットの色の番号。"""
        e = self.effect
        seq = np.asarray(e.colors, np.intp)
        expanded = _expand(e.lengths)
        if e.mode == "blink":
            return seq[expanded[(t + self.pos) % len(expanded)]]
        shift = int(expanded[t % len(expanded)])
        k = len(seq)
        j = (self.pos + shift) % k if e.direction == "forward" else (self.pos - shift) % k
        return seq[j]


def _expand(lengths: list[int]) -> np.ndarray:
    """長さ [6, 1] → [0, 0, 0, 0, 0, 0, 1]（np.repeat は使わない）。"""
    out: list[int] = []
    for i, n in enumerate(lengths):
        out += [i] * int(n)
    return np.asarray(out, np.intp)


def _area(rects: list[list[int]], size: tuple[int, int], n: int) -> np.ndarray:
    w, h = size
    if not rects:
        return np.ones((h, w), bool)
    m = np.zeros((h, w), bool)
    for r in rects:
        x, y, rw, rh = r
        if x + rw > w or y + rh > h:
            raise AnimateError(f"効果 {n} の四角（X {x}・Y {y}・幅 {rw}・高さ {rh}）が絵（{w}×{h} ドット）からはみ出しています")
        m[y:y + rh, x:x + rw] = True
    return m


def plan_effect(pic: Picture, e: Effect, n: int, warnings: list[str]) -> Plan:
    k = len(pic.palette)
    bad = [c for c in e.colors if c >= k]
    if bad:
        raise AnimateError(f"効果 {n} の色の番号 {','.join(map(str, bad))} はパレットにありません（0〜{k - 1} 番）")
    area = _area(e.rects, pic.size, n)
    idx = pic.index
    present = [int(np.count_nonzero(area & (idx == c))) for c in e.colors]
    outside = [int(np.count_nonzero(~area & (idx == c))) for c in e.colors]
    name = f"効果 {n}（{MODE_LABELS[e.mode]} {','.join(map(str, e.colors))}）"
    blobs = 0
    if e.mode == "blink":
        moving = area & (idx == e.colors[0])
        if not moving.any():
            warnings.append(f"{name}: 場所の中に並びの最初の色（{e.colors[0]} 番）のドットが無いので、何も変わりません")
        if e.stagger and moving.any():
            lab = label_blobs(idx, moving)
            starts, inv = np.unique(lab[moving], return_inverse=True)
            blobs = int(len(starts))
            pos = stagger_offsets(starts, pic.size[0], e.seed, e.steps)[inv.reshape(-1)]
        else:
            pos = np.zeros(int(np.count_nonzero(moving)), np.intp)
    else:
        moving = area & np.isin(idx, np.asarray(e.colors, idx.dtype))
        if not moving.any():
            warnings.append(f"{name}: 場所の中に並びの色のドットが 1 つも無いので、何も変わりません")
        elif sum(1 for c in present if c) == 1:
            warnings.append(f"{name}: 場所の中に並びの色が 1 色しか無いので、流れては見えません（全体が一緒に色を変えるだけ）。"
                            "先に何段かの色を描いておくと流れます")
        lut = np.zeros(k, np.intp)
        lut[np.asarray(e.colors, np.intp)] = np.arange(len(e.colors), dtype=np.intp)
        pos = lut[idx[moving].astype(np.intp)]
    return Plan(e, moving, np.asarray(pos, np.intp), present, outside, blobs)


def frame_times(effects: list[Effect]) -> tuple[list[int], int]:
    """コマの始まりの時刻（ミリ秒）と、1 周の長さ（すべての効果の 1 周の最小公倍数）。240 コマを超えたら止める。"""
    loop = 1
    for e in effects:
        loop = math.lcm(loop, e.period_ms)
    # 入れ替わる時刻の数（効果の時間の倍数の和集合）を、並べる前に数える（包除原理）
    steps = [e.ms for e in effects]
    count = 0
    for mask in range(1, 1 << len(steps)):
        m, bits = 1, 0
        for i, s in enumerate(steps):
            if mask >> i & 1:
                m, bits = math.lcm(m, s), bits + 1
        count += (loop // m) * (1 if bits % 2 else -1)
    if count > MAX_FRAMES:
        detail = "・".join(f"効果 {i + 1} は {e.ms} ミリ秒×{e.steps} 回＝{e.period_ms} ミリ秒" for i, e in enumerate(effects))
        raise AnimateError(f"すべての効果がそろうまでに {count} コマ（{loop} ミリ秒）かかります（{MAX_FRAMES} コマまで）。"
                           f"1 周の長さ（{detail}）がそろうように、時間を同じにするか、長さの合計を同じか倍数にしてください")
    times = sorted({t for e in effects for t in range(0, loop, e.ms)})
    return times, loop


@dataclass
class AnimateResult:
    gif: bytes
    info: dict
    frames: list[np.ndarray]


def animate_picture(pic: Picture, settings: AnimateSettings, source: str = "") -> AnimateResult:
    warnings: list[str] = []
    plans = [plan_effect(pic, e, i + 1, warnings) for i, e in enumerate(settings.effects)]
    for a in range(len(plans)):
        for b in range(a + 1, len(plans)):
            both = plans[a].moving & plans[b].moving
            if both.any():
                ys, xs = np.nonzero(both)
                raise AnimateError(f"効果 {a + 1} と効果 {b + 1} が同じドットを動かします（{int(both.sum())} ドット。"
                                   f"たとえば X {int(xs[0])}・Y {int(ys[0])}）。四角か色の並びを変えて、重ならないようにしてください")
    times, loop = frame_times(settings.effects)
    frames, durations = [], []
    pal = pic.palette
    for i, t0 in enumerate(times):
        idx = pic.index.copy()
        for p in plans:
            if p.moving.any():
                idx[p.moving] = p.colors_at(t0 // p.effect.ms).astype(idx.dtype)
        frame = pic.base.copy()
        changed = idx != pic.index
        frame[changed] = pal[idx[changed].astype(np.intp)]
        frames.append(frame)
        durations.append((times[i + 1] if i + 1 < len(times) else loop) - t0)
    gif = make_gif(frames, durations, scale=settings.scale, background=None)
    w, h = pic.size
    counts = pic.counts()
    info = {
        "app": APP, "version": FORMAT_VERSION, "source": source,
        "width": w, "height": h, "indexed_png": pic.indexed,
        "palette": [{"index": i, "hex": "#%02x%02x%02x" % tuple(int(v) for v in c[:3]),
                     **({} if int(c[3]) == 255 else {"alpha": int(c[3])}), "count": counts[i]}
                    for i, c in enumerate(pal)],
        "effects": [{**p.effect.to_json(), "moving": int(np.count_nonzero(p.moving)),
                     "in_area": p.present, "outside": p.outside, "period_ms": p.effect.period_ms,
                     **({"blobs": p.blobs} if p.effect.mode == "blink" and p.effect.stagger else {})}
                    for p in plans],
        "scale": settings.scale,
        "loop_ms": loop,
        "frames": len(frames),
        "gif": {k: v for k, v in gif.summary().items() if k != "warnings"},
        "warnings": warnings + gif.warnings,
    }
    return AnimateResult(gif.data, info, frames)


def info_json_text(info: dict) -> str:
    from .convert import info_json_text as text
    return text(info)


def animate_bytes(data: bytes, source: str = "", settings: AnimateSettings | dict | None = None) -> dict:
    """PNG のバイト列から GIF と JSON を作る（CLI とブラウザ版で共通。例外は投げる）。

    戻り値: {"gif": bytes, "json": str, "info": dict, "result": AnimateResult}
    """
    if not isinstance(settings, AnimateSettings):
        settings = AnimateSettings.from_dict(dict(settings or {}))
    res = animate_picture(read_picture(data), settings, source)
    return {"gif": res.gif, "json": info_json_text(res.info), "info": res.info, "result": res}


# ---- ブラウザ版（Pyodide）向け ----

def _error(e: BaseException) -> str:
    if isinstance(e, AnimateError):
        return str(e)
    from .convert import friendly_error
    return friendly_error(e).replace("変換できませんでした", "動かせませんでした")


def source_for_web(data: bytes) -> str:
    """画面の「色を入れ替えて動かす」で絵を読んだとき: 大きさ・パレット（番号の順。ドット数つき）。"""
    try:
        pic = read_picture(data)
        counts = pic.counts()
        w, h = pic.size
        pal = [{"index": i, "hex": "#%02x%02x%02x" % tuple(int(v) for v in c[:3]), "alpha": int(c[3]), "count": counts[i]}
               for i, c in enumerate(pic.palette)]
        return json.dumps({"ok": True, "width": w, "height": h, "indexed_png": pic.indexed, "palette": pal},
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"ok": False, "error": _error(e)}, ensure_ascii=False)


def animate_for_web(data: bytes, name: str = "", settings_json: str = "{}") -> str:
    """画面の「GIF を作る」。結果は JSON 文字列（GIF は base64、JSON ファイルの中身は文字列のまま）。例外は投げない。"""
    try:
        values = json.loads(settings_json or "{}")
        out = animate_bytes(data, name, values)
    except Exception as e:
        res = {"ok": False, "error": _error(e)}
        if not isinstance(e, AnimateError):
            from .convert import error_detail
            res["detail"] = error_detail(e)
        return json.dumps(res, ensure_ascii=False)
    info = out["info"]
    return json.dumps({"ok": True, "gif_base64": base64.b64encode(out["gif"]).decode("ascii"), "json_text": out["json"],
                       "frames": info["frames"], "loop_ms": info["loop_ms"], "effects": info["effects"],
                       "gif": info["gif"], "warnings": info["warnings"],
                       "settings_text": settings_text(AnimateSettings.from_dict(values))}, ensure_ascii=False)


def settings_read_for_web(text: str) -> str:
    """画面の「設定を読む」。CLI の --effects と同じ読み方で、確かめた形の設定を返す。"""
    try:
        s = AnimateSettings.from_dict(json.loads(text))
    except json.JSONDecodeError:
        return json.dumps({"ok": False, "error": "JSON として読めませんでした"}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"ok": False, "error": _error(e)}, ensure_ascii=False)
    return json.dumps({"ok": True, "settings": s.to_json(), "text": settings_text(s)}, ensure_ascii=False)


def spec() -> dict:
    """画面に埋め込む値（上限・既定）。"""
    return {"max_effects": MAX_EFFECTS, "max_frames": MAX_FRAMES, "default_ms": DEFAULT_MS, "tick_ms": TICK_MS,
            "max_ms": MAX_MS, "max_length": MAX_LENGTH, "scale": {"min": MIN_SCALE, "max": MAX_SCALE, "default": DEFAULT_SCALE},
            "modes": [{"value": m, "label": MODE_LABELS[m]} for m in MODES],
            "directions": [{"value": d, "label": DIRECTION_LABELS[d]} for d in DIRECTIONS]}
