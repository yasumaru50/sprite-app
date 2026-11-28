"""素材ごとに別の PNG で保存する（「コマが並んだ絵」の切り分けを、動きではなく素材の集まりとして使う）。

家具・小物などを 2×2 などに並べて 1 枚で描かせ、まとめて変換（格子とパレットは全部で共通）してから、1 つずつのファイルにする。

- 1 つの素材 = 切り分けた 1 コマ。透明な余白を切り詰めた絵を `<出力名>_item01.png`、`_item02.png`… に書く
  （番号は切り分けの順: 左→右、上の段→下の段。つなげたときは全部のファイルで通し）
- 使うのは変換・範囲・ちらつき・手の直し（「ドットを直す」）の後のコマ（`FramesResult.frames`）。再生の順番・r・
  コマごとの上げ下げ・縦横のそろえ方・左右反転は使わない（切り詰めるので、そろえた位置は残らない）
- キャンバスを倍数にそろえる（`canvas.py`）を設定していれば素材ごとに余白を足す（並べ方もそのまま）
- 一覧の JSON `<出力名>_items.json` に、ファイル名・幅・高さ・pivot（足元。`canvas.image_info()` と同じ意味）・
  元の画像のどこから切ったか（`source`。コマの範囲。元の画像の画素）・倍数をそろえたら `canvas` を書く
- 絵は拡大・縮小しない（透明な余白を足すだけ）。描かれている所が無いコマ（手の直しで全部消したなど）は書かずに警告する
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from . import canvas as C

KIND = "sprite_items"
SUFFIX = "items"   # 一覧の JSON: <出力名>_items.json


@dataclass
class Item:
    """1 つの素材。`rgba` は保存する絵（倍数にそろえたら余白を足したもの）、`info` は一覧の JSON の 1 行。"""

    name: str
    file_name: str
    rgba: np.ndarray
    info: dict = field(default_factory=dict)


def item_label(k: int, total: int) -> str:
    """k 番目（1 から）の素材の名前（item01・item02…。100 個以上なら桁を増やす）。"""
    return f"item{k:0{max(2, len(str(int(total))))}d}"


def file_name(stem: str, label: str) -> str:
    return f"{stem}_{label}.png"


def json_name(stem: str) -> str:
    return f"{stem}_{SUFFIX}.json"


def _content_box(alpha: np.ndarray):
    ys = np.flatnonzero(alpha.any(axis=1))
    xs = np.flatnonzero(alpha.any(axis=0))
    if not len(ys):
        return None
    return int(xs[0]), int(ys[0]), int(xs[-1]) + 1, int(ys[-1]) + 1


def make_items(res, stem: str, multiple=0, align=None) -> tuple[list[Item], list[str]]:
    """コマの変換の結果（`frames.FramesResult`）から素材を作る。戻り値は (素材の並び, 警告)。"""
    multiple, align = C.check(multiple, align)
    total = len(res.frames)
    joined = bool(getattr(res, "joined", False))
    items: list[Item] = []
    warnings: list[str] = []
    for k, frame in enumerate(res.frames, start=1):
        label = item_label(k, total)
        a = np.asarray(frame, np.uint8)
        box = _content_box(a[..., 3] > 0)
        if box is None:
            warnings.append(f"{k} コマ目は描かれている所が無いので、素材 {label} を書きませんでした")
            continue
        x0, y0, x1, y1 = box
        img = np.ascontiguousarray(a[y0:y1, x0:x1])
        h, w = img.shape[:2]
        rec = C.record(w, h, multiple, align) if multiple else {"left": 0, "right": 0, "top": 0, "bottom": 0}
        if multiple:
            img = C.pad_image(img, rec)
        out_h, out_w = img.shape[:2]
        gy = h + rec["top"]
        b = res.boxes[k - 1]
        src = {"frame": k}
        if joined:
            fname, fk = res.sources[k - 1]
            src.update({"file": str(fname), "file_frame": int(fk)})
        src.update({"x": int(b.x0), "y": int(b.y0), "width": int(b.x1 - b.x0), "height": int(b.y1 - b.y0)})
        fn = file_name(stem, label)
        info = {"name": label, "image": fn, "width": int(out_w), "height": int(out_h),
                "pivot": {"x": w / 2 + rec["left"], "y": int(gy)}, "ground_y": int(gy), "source": src}
        if multiple:
            info["canvas"] = dict(rec)
        items.append(Item(name=label, file_name=fn, rgba=img, info=info))
    return items, warnings


def items_info(items: list[Item], res) -> dict:
    """一覧の JSON の辞書。"""
    dx, dy = (float(v) for v in res.dot_size)
    return {"version": 1, "kind": KIND, "count": len(items),
            "dot_size": {"x": round(dx, 3), "y": round(dy, 3)},
            "items": [it.info for it in items]}


def items_json(items: list[Item], res) -> str:
    return json.dumps(items_info(items, res), ensure_ascii=False, indent=2) + "\n"


def summary(it: Item) -> str:
    """表示の 1 行（「item01: 39×32（元の 1 コマ目）」。倍数にそろえたら「→ 48×32」も）。"""
    rec = it.info.get("canvas")
    size = f"{it.info['width']}×{it.info['height']}"
    if rec:
        size = f"{rec['width']}×{rec['height']} → {size}"
    src = it.info["source"]
    where = f"{src['file']} の {src['file_frame']} コマ目" if "file" in src else f"{src['frame']} コマ目"
    return f"{it.name}: {size}（{where}）"
