"""Still App のパレット（CLI の --palette・--save-palette、画面の「パレットを読む」「パレットを保存」）。

- 読んだパレットはファイルの順のまま使い、使わない色も残す（ほかの絵と番号がそろう）
- 色を選ぶ・4096 色に丸める・似た色をまとめるはしない。輪郭の線・余白はパレットのいちばん暗い色
- 保存は PNG の番号の順（並べ替えない）。保存して読み直すと同じ PNG になる
- パレットを使わないときの出力は前と同じ（設定の JSON に palette を書かない）
- CLI と画面（still_for_web）の出力はバイト単位で同じ
"""
from __future__ import annotations

import base64
import io
import json
from contextlib import redirect_stderr, redirect_stdout

import numpy as np
import pytest
from PIL import Image

from apps.still import cli
from retrocore.still import guide
from retrocore.still.convert import (StillSettings, convert_still_bytes, palette_read_for_web, palette_save_for_web,
                                     palette_text, still_for_web)
from synth_still import enlarge_scene, make_scene

# 暗い色が 1 行目でないパレット（使わない色 #00ff00 も入れる）
PAL = ["#e0e0e0", "#00ff00", "#202020", "#c04040", "#4060c0", "#d0b080", "#808080", "#60a060"]


@pytest.fixture(scope="module")
def src(tmp_path_factory):
    d = tmp_path_factory.mktemp("still_pal")
    buf = io.BytesIO()
    Image.fromarray(enlarge_scene(make_scene(), seed=1)).save(buf, format="PNG")
    (d / "room.png").write_bytes(buf.getvalue())
    (d / "pal.hex").write_text("".join(c[1:] + "\n" for c in PAL), encoding="utf-8")
    return d


def _run(args):
    err = io.StringIO()
    with redirect_stdout(io.StringIO()), redirect_stderr(err):
        code = cli.main([str(a) for a in args])
    return code, err.getvalue()


def _png_palette(path_or_bytes):
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else path_or_bytes.read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        assert im.mode == "P"
        n = len(im.palette.getdata()[1]) // 3
        return np.array(im.getpalette()[:3 * n], np.uint8).reshape(-1, 3), np.asarray(im)


def _hexes(cols):
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in np.asarray(cols).tolist()]


@pytest.mark.parametrize("mode", ["pc98", "modern"])
def test_fixed_palette_keeps_file_order_and_unused_colors(src, mode):
    out = convert_still_bytes((src / "room.png").read_bytes(), "room.png", {"mode": mode, "palette": PAL})
    pal, idx = _png_palette(out["png"])
    assert _hexes(pal) == PAL                       # ファイルの順のまま、全部の色（#00ff00 は使っていない）
    info = out["info"]
    assert [p["hex"].lower() for p in info["palette"]] == PAL
    assert info["palette"][1]["count"] == 0 and sum(p["count"] for p in info["palette"]) == idx.size
    assert info["settings"]["palette"] == [c.upper().replace("#", "#") for c in PAL]
    assert "merged_similar" not in info["colors"] and info["colors"]["merged_by_4bit"] == 0


def test_non_4bit_colors_are_used_as_they_are_with_a_warning(src):
    out = convert_still_bytes((src / "room.png").read_bytes(), "room.png", {"mode": "pc98", "palette": PAL})
    assert any("4096 色ではありません" in w for w in out["info"]["warnings"])
    ok = ["#000000", "#ffffff", "#ff0000", "#0000ff", "#00ff00", "#888888"]
    out = convert_still_bytes((src / "room.png").read_bytes(), "room.png", {"mode": "pc98", "palette": ok})
    assert not any("4096" in w for w in out["info"]["warnings"])


def test_outline_and_canvas_use_the_darkest_color(src):
    out = convert_still_bytes((src / "room.png").read_bytes(), "room.png",
                              {"mode": "pc98", "palette": PAL, "outline": True, "canvas": [64, 40], "tidy_dots": True})
    pal, idx = _png_palette(out["png"])
    info = out["info"]
    assert info["canvas"]["fill"] == {"index": 2, "hex": "#202020"}
    assert idx[0, 0] == 2 and idx[-1, -1] == 2       # 余白はいちばん暗い色（2 番）
    assert info["outline"]["drawn"] > 0
    assert _hexes(pal) == PAL


def test_without_palette_the_output_is_unchanged(src):
    data = (src / "room.png").read_bytes()
    a = convert_still_bytes(data, "room.png", {"mode": "pc98"})
    b = convert_still_bytes(data, "room.png", StillSettings())
    assert a["png"] == b["png"] and a["json"] == b["json"]
    assert "palette" not in a["info"]["settings"]


def test_save_and_load_back_gives_the_same_picture(src, tmp_path):
    code, _ = _run([src / "room.png", "--out", tmp_path / "a", "--save-palette", tmp_path / "a.gpl",
                    "--save-palette", tmp_path / "a.hex"])
    assert code == 0
    pal, idx = _png_palette(tmp_path / "a.png")
    gpl = (tmp_path / "a.gpl").read_text(encoding="utf-8")
    assert gpl.startswith("GIMP Palette\nName: a\n")
    assert (tmp_path / "a.hex").read_text(encoding="utf-8") == "".join(c[1:] + "\n" for c in _hexes(pal))  # 番号の順
    for ext in ("gpl", "hex"):
        code, _ = _run([src / "room.png", "--out", tmp_path / f"b_{ext}", "--palette", tmp_path / f"a.{ext}"])
        assert code == 0
        pal2, idx2 = _png_palette(tmp_path / f"b_{ext}.png")
        assert np.array_equal(pal2, pal) and np.array_equal(idx2, idx)


def test_cli_and_web_are_the_same(src, tmp_path):
    code, _ = _run([src / "room.png", "--out", tmp_path / "c", "--palette", src / "pal.hex", "--outline",
                    "--save-palette", tmp_path / "c.gpl"])
    assert code == 0
    read = json.loads(palette_read_for_web((src / "pal.hex").read_bytes(), "pal.hex"))
    assert read == {"ok": True, "colors": PAL}
    got = json.loads(still_for_web((src / "room.png").read_bytes(), "room.png",
                                   json.dumps({"mode": "pc98", "palette": read["colors"], "outline": True})))
    assert got["ok"]
    assert base64.b64decode(got["png_base64"]) == (tmp_path / "c.png").read_bytes()
    assert got["json_text"].encode("utf-8") == (tmp_path / "c.json").read_bytes()
    saved = json.loads(palette_save_for_web(json.dumps([p["hex"] for p in got["palette"]]), "c.gpl"))
    assert saved["ok"] and saved["text"].encode("utf-8") == (tmp_path / "c.gpl").read_bytes()


@pytest.mark.parametrize("args, words", [
    (["--palette", "nothing.hex"], "読み込めません"),
    (["--palette", "pal.txt"], ".hex / .gpl / .png"),
    (["--save-palette", "x.png"], "--save-palette"),
])
def test_cli_errors(src, tmp_path, args, words):
    (src / "pal.txt").write_text("ff0000\n", encoding="utf-8")
    args = [str(src / a) if a.endswith((".hex", ".txt")) else a for a in args]
    with pytest.raises(SystemExit):
        _run([src / "room.png", "--out", tmp_path / "e", *args])


def test_palette_text_keeps_order():
    pal = np.array([[255, 255, 255], [0, 0, 0]], np.uint8)
    assert palette_text(pal, "p.hex") == "ffffff\n000000\n"


def test_guide_has_the_extras():
    g = guide.spec()
    assert set(g["extras"]) == {"palette", "save_palette", "record"}
    text = cli.build_parser().format_help()
    flat = "".join(text.split())
    for key in ("palette", "save_palette", "record"):
        assert "".join(guide.EXTRAS[key]["lead"].split()) in flat


def test_template_has_the_controls():
    from pathlib import Path
    html = (Path(__file__).resolve().parents[1] / "apps" / "still" / "web" / "template.html").read_text(encoding="utf-8")
    for key in ('data-guide-extra="palette"', 'data-guide-extra="save_palette"', 'id="palette-file"', 'id="dl-palette-gpl"',
                'type: "palette-read"', 'type: "palette-save"', "palette: stillPalette.colors"):
        assert key in html, key
