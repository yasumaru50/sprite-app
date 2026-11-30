"""Godot 4 のサンプル（apps/sprite/godot_sample/）。Godot は動かさず、ファイルの中身だけを確かめる。

- sprites/ の絵と JSON が、今の変換の結果と同じ（tools/make_godot_sample.py --check）
- project.godot に README の設定（Nearest・ピクセルに合わせる・integer の拡大）が入っている
- 画面とスクリプトが指すファイルがある。JSON は GDScript が読む項目を持つ
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "apps" / "sprite" / "godot_sample"
sys.path.insert(0, str(ROOT / "tools"))

import make_godot_sample  # noqa: E402


def _res(path: str) -> Path:
    assert path.startswith("res://")
    return SAMPLE / path[len("res://"):]


def test_sprites_are_up_to_date(capsys):
    assert make_godot_sample.main(["--check"]) == 0, capsys.readouterr().out


def test_project_settings():
    text = (SAMPLE / "project.godot").read_text(encoding="utf-8")
    for line in ('run/main_scene="res://main.tscn"', "textures/canvas_textures/default_texture_filter=0",
                 "2d/snap/snap_2d_transforms_to_pixel=true", 'window/stretch/mode="viewport"',
                 'window/stretch/scale_mode="integer"', "window/size/viewport_width=320",
                 "window/size/viewport_height=180"):
        assert line in text.splitlines(), line


def test_scene_and_scripts_point_to_files():
    scene = (SAMPLE / "main.tscn").read_text(encoding="utf-8")
    paths = re.findall(r'path="(res://[^"]+)"', scene)
    assert sorted(paths) == ["res://hero.gd", "res://items.gd"]
    for p in paths:
        assert _res(p).exists()
    for script in ("hero.gd", "items.gd"):
        m = re.search(r'@export_file\("\*\.json"\) var \w+ := "(res://[^"]+)"', (SAMPLE / script).read_text(encoding="utf-8"))
        assert m and _res(m[1]).exists(), script


def test_anims_json_has_what_hero_gd_reads():
    path = re.search(r'"(res://[^"]+)"', (SAMPLE / "hero.gd").read_text(encoding="utf-8"))[1]
    data = json.loads(_res(path).read_text(encoding="utf-8"))
    sheet = Image.open(_res(path).parent / data["image"])
    assert list(data["animations"]) == ["idle", "walk", "jump"] and "default" not in data["animations"]
    assert data["animations"]["jump"]["loop"] is False and data["animations"]["walk"]["loop"] is True
    for a in data["animations"].values():
        assert a["duration_ms"] > 0 and a["frames"]
        for i in a["frames"]:
            f = data["frames"][i]
            assert f["index"] == i and f["x"] + f["width"] <= sheet.width and f["y"] + f["height"] <= sheet.height
    assert data["ground_y"] == data["frame_height"]


def test_items_json_has_what_items_gd_reads():
    path = re.search(r'"(res://[^"]+)"', (SAMPLE / "items.gd").read_text(encoding="utf-8"))[1]
    data = json.loads(_res(path).read_text(encoding="utf-8"))
    assert data["kind"] == "sprite_items" and data["count"] == len(data["items"]) == 4
    for it in data["items"]:
        im = Image.open(_res(path).parent / it["image"])
        assert im.size == (it["width"], it["height"]) and it["ground_y"] == it["height"]
        assert 0 <= it["pivot"]["x"] <= it["width"]
