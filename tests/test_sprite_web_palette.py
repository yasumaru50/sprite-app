"""ブラウザ版のパレット（画面の「パレットを読む」と「使った色をパレットで保存」）。

- 読む: `palette_read_for_web()` は CLI の --palette（`load_palette()`）と同じ色を、ファイルの順で返す
- 保存: `palette_save_for_web()` は CLI の --save-palette と同じ中身（バイト単位）
- 画面の設定の "palette"（"#rrggbb" の並び）で変換した結果は、CLI の --palette の結果とバイト単位で同じ
  （1 枚の絵・コマが並んだ絵・動きをまとめたときの .anims.json の settings）
- パレットを選ばないときの出力は今までと同じ（設定に "palette" を送らない）
"""
from __future__ import annotations

import base64
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from apps.sprite import cli
from retrocore.sprite import SpriteSettings
from retrocore.sprite.convert import (anims_convert_bytes, anims_sheets, convert_for_web, frames_convert_bytes, palette_colors,
                                      palette_read_for_web, palette_save_for_web)
from retrocore.sprite.palette import load_palette, save_palette
from synth_sprite import enlarge_like_ai, make_pixel_sprite
from test_sprite_frames import make_strip

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "apps" / "sprite" / "web" / "template.html"
PAL = ["#202020", "#e04040", "#f0d0b0", "#4060c0", "#ffffff", "#806040"]


def _run(args):
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        return cli.main([str(a) for a in args])


def _png(path: Path) -> bytes:
    return path.read_bytes()


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    d = tmp_path_factory.mktemp("pal")
    p = d / "hero.png"
    Image.fromarray(enlarge_like_ai(make_pixel_sprite(), seed=3)[0], "RGBA").save(p)
    (d / "game.hex").write_text("".join(c[1:] + "\n" for c in PAL), encoding="utf-8")
    return d


@pytest.mark.parametrize("name, text", [
    ("a.hex", "ff0000\n#00ff00\n; memo\nff0000\n"),
    ("a.gpl", "GIMP Palette\nName: x\nColumns: 4\n#\n255 0 0 red\n0 0 255\n"),
])
def test_read_same_as_cli(tmp_path, name, text):
    (tmp_path / name).write_text(text, encoding="utf-8")
    got = json.loads(palette_read_for_web(text.encode("utf-8"), name))
    assert got["ok"]
    want = load_palette(tmp_path / name)
    assert got["colors"] == [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in want.tolist()]
    assert np.array_equal(palette_colors(got["colors"]), want)


def test_read_png_same_as_cli(tmp_path):
    a = np.zeros((2, 3, 4), np.uint8)
    a[0, 0] = (10, 20, 30, 255)
    a[0, 2] = (200, 0, 0, 255)
    a[1, 1] = (10, 20, 30, 255)
    Image.fromarray(a, "RGBA").save(tmp_path / "p.png")
    got = json.loads(palette_read_for_web((tmp_path / "p.png").read_bytes(), "p.png"))
    assert got == {"ok": True, "colors": ["#0a141e", "#c80000"]}
    assert np.array_equal(palette_colors(got["colors"]), load_palette(tmp_path / "p.png"))


@pytest.mark.parametrize("name, data, words", [
    ("a.txt", b"ff0000", ".hex / .gpl / .png"),
    ("a.hex", b"", "色がありません"),
    ("a.hex", b"red\n", "RRGGBB"),
    ("a.gpl", b"ff0000\n", "GIMP Palette"),
    ("a.png", b"not png", "読み込めません"),
])
def test_read_errors(name, data, words):
    got = json.loads(palette_read_for_web(data, name))
    assert not got["ok"] and words in got["error"]


@pytest.mark.parametrize("values, words", [
    ([], "1 色以上"), (["#12345"], "#rrggbb"), ([[1, 2]], "[R, G, B]"), ([[1, 2, 300]], "0〜255"), ("#ffffff", "並び"),
])
def test_palette_values_errors(values, words):
    with pytest.raises(ValueError, match=words):
        SpriteSettings.from_dict({"palette": values})


@pytest.mark.parametrize("ext", ["gpl", "hex"])
def test_save_same_as_cli(src, tmp_path, ext):
    out = tmp_path / "hero.png"
    assert _run([src / "hero.png", "-o", out, "--save-palette", tmp_path / f"hero_sprite_palette.{ext}"]) == 0
    got = json.loads(palette_save_for_web(out.read_bytes(), f"hero_sprite_palette.{ext}"))
    assert got["ok"] and got["text"].encode("utf-8") == (tmp_path / f"hero_sprite_palette.{ext}").read_bytes()
    assert got["count"] == len(load_palette(tmp_path / f"hero_sprite_palette.{ext}"))
    assert not json.loads(palette_save_for_web(out.read_bytes(), "x.png"))["ok"]


def test_save_palette_file_is_unchanged(tmp_path):
    """save_palette() の中身は前と同じ（.gpl の Name: はファイル名から、name を渡せばその名前）。"""
    cols = np.array([[255, 0, 0], [0, 0, 0]], np.uint8)
    save_palette(cols, tmp_path / "a.gpl")
    save_palette(cols, tmp_path / "b.gpl", name="hero", sort=False)
    assert (tmp_path / "a.gpl").read_text(encoding="utf-8") == \
        "GIMP Palette\nName: a\nColumns: 8\n#\n  0   0   0\t#000000\n255   0   0\t#FF0000\n"
    assert (tmp_path / "b.gpl").read_text(encoding="utf-8").startswith("GIMP Palette\nName: hero\n#".replace("#", "Columns: 8\n#"))
    assert (tmp_path / "b.gpl").read_text(encoding="utf-8").splitlines()[4] == "255   0   0\t#FF0000"


def test_single_image_same_as_cli(src, tmp_path):
    out = tmp_path / "hero.png"
    assert _run([src / "hero.png", "-o", out, "--palette", src / "game.hex"]) == 0
    got = json.loads(convert_for_web((src / "hero.png").read_bytes(), json.dumps({"colors": 12, "palette": PAL})))
    assert got["ok"]
    assert base64.b64decode(got["png_base64"]) == out.read_bytes()
    used = {tuple(c) for c in np.asarray(Image.open(out).convert("RGBA")).reshape(-1, 4) if c[3]}
    assert {c[:3] for c in used} <= {tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in PAL}
    plain = json.loads(convert_for_web((src / "hero.png").read_bytes(), json.dumps({"colors": 12})))
    assert plain["png_base64"] != got["png_base64"]   # パレットを選ばないときは今までどおり（色が違う）


def test_frames_same_as_cli(src, tmp_path):
    strip = tmp_path / "walk.png"
    Image.fromarray(make_strip(3), "RGBA").save(strip)
    out = tmp_path / "o" / "walk.png"
    assert _run([strip, "--frames", "-o", out, "--palette", src / "game.hex"]) == 0
    res = frames_convert_bytes(strip.read_bytes(), {"settings": {"palette": PAL}, "frames": {}, "name": "walk"})
    assert res["ok"], res.get("error")
    assert res["png"] == out.read_bytes()


def test_anims_config_with_palette(src, tmp_path):
    """画面で保存した .anims.json（settings に palette が入る）を CLI で使うと、画面と同じ絵になる。"""
    for n, k in (("idle.png", 1), ("walk.png", 3)):
        Image.fromarray(make_strip(k, seed=k), "RGBA").save(tmp_path / n)
    anims = {"anims": [{"name": "idle", "files": ["idle.png"]}, {"name": "walk", "files": ["walk.png"]}]}
    res = anims_convert_bytes([("idle.png", (tmp_path / "idle.png").read_bytes()),
                               ("walk.png", (tmp_path / "walk.png").read_bytes())],
                              {"settings": {"palette": PAL}, "anims": anims})
    assert res["ok"], res.get("error")
    sheets = anims_sheets({"token": res["token"], "base": "hero", "anims": anims, "settings": {"palette": PAL}})
    assert sheets["ok"], sheets.get("error")
    cfg = json.loads(sheets["config_json"])
    assert cfg["settings"]["palette"] == PAL
    (tmp_path / "hero.anims.json").write_text(sheets["config_json"], encoding="utf-8")
    out = tmp_path / "o" / "hero.png"
    assert _run(["--anims", tmp_path / "hero.anims.json", "-o", out]) == 0
    assert res["png"] == out.read_bytes()
    sheet = sheets["sheets"][0]
    assert sheet["png"] == (out.parent / sheet["name"]).read_bytes()


def test_template_has_the_controls():
    html = TEMPLATE.read_text(encoding="utf-8")
    for key in ('id="palette-file"', 'id="palette-clear"', 'id="dl-palette-gpl"', 'id="dl-palette-hex"',
                'type: "palette-read"', 'type: "palette-save"', "palette_read_for_web", "palette_save_for_web",
                "out.palette = palette.colors"):
        assert key in html, key
