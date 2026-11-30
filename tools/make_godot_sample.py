"""Godot 4 のサンプル（apps/sprite/godot_sample/）の絵と JSON を作り直す。

入力はコードで合成した絵（tests/ の make_strip・make_jump_strip・make_rows。AI 画像風に広げたもの）で、
CLI と同じ `apps.sprite.cli.main()` で変換する:

- 動きをまとめたシート（--anims。idle 1 コマ・walk 4 コマ・jump 3 コマ）→ sprites/hero_anims_<幅>x<高さ>_<N>f.png / .json
- 素材ごとに別の PNG（--frames --items。2 段 × 2 列）→ sprites/props_item01.png… と props_items.json

    python tools/make_godot_sample.py          # sprites/ を作り直す
    python tools/make_godot_sample.py --check  # sprites/ が今の変換の結果と同じか確かめる（違えば終了コード 1）
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from PIL import Image  # noqa: E402

from apps.sprite import cli  # noqa: E402
from test_sprite_frames import make_strip  # noqa: E402
from test_sprite_jump_spin import make_jump_strip  # noqa: E402
from test_sprite_rows import make_rows  # noqa: E402

SAMPLE = ROOT / "apps" / "sprite" / "godot_sample"
SPRITES = SAMPLE / "sprites"

ANIMS = {"version": 1, "kind": "sprite_anims", "name": "anims",
         "anims": [{"name": "idle", "files": ["idle.png"]},
                   {"name": "walk", "files": ["walk.png"], "duration_ms": 150},
                   {"name": "jump", "files": ["jump.png"], "align_y": "keep", "loop": False, "duration_ms": 120}]}


def build(out: Path) -> dict[str, bytes]:
    """サンプルの絵と JSON を作る。ファイル名 → バイト列。"""
    src = out / "src"
    src.mkdir(parents=True)
    for name, art in (("idle", make_strip(1, seed=9)), ("walk", make_strip(4)), ("jump", make_jump_strip(seed=5)),
                      ("props", make_rows(2, 2))):
        Image.fromarray(art, "RGBA").save(src / f"{name}.png")
    (src / "hero.anims.json").write_text(json.dumps(ANIMS), encoding="utf-8")
    dst = out / "dst"
    with contextlib.redirect_stdout(io.StringIO()):
        for args in (["--anims", str(src / "hero.anims.json"), "-o", str(dst / "hero.png")],
                     [str(src / "props.png"), "--frames", "--items", "-o", str(dst / "props.png")]):
            if cli.main(args) != 0:
                raise SystemExit(f"変換に失敗しました: {args}")
    keep = [p for p in sorted(dst.iterdir())
            if p.name.startswith("hero_anims_") or p.name.startswith("props_item")]
    return {p.name: p.read_bytes() for p in keep}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="作り直さずに、sprites/ が今の結果と同じか確かめる")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as tmp:
        files = build(Path(tmp))
    now = {p.name: p.read_bytes() for p in sorted(SPRITES.glob("*")) if p.suffix in (".png", ".json")} \
        if SPRITES.exists() else {}
    if a.check:
        if now != files:
            print("apps/sprite/godot_sample/sprites/ が古いです。python tools/make_godot_sample.py で作り直してください")
            return 1
        print("apps/sprite/godot_sample/sprites/ は最新です")
        return 0
    SPRITES.mkdir(parents=True, exist_ok=True)
    for name in set(now) - set(files):
        (SPRITES / name).unlink()
    for name, data in files.items():
        (SPRITES / name).write_bytes(data)
    print(f"{SPRITES.relative_to(ROOT)} に {len(files)} 個のファイルを書きました: {', '.join(sorted(files))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
