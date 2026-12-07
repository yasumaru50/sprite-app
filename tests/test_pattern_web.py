"""Pattern App のブラウザ版（`retrocore/pattern/web.py`・`tools/build_pattern_web.py`）のテスト。

画面から呼ぶ関数が、CLI（`python -m apps.pattern`）とバイト単位で同じファイルを作るかを確かめる。
"""

import base64
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import build_pattern_web  # noqa: E402
from apps.pattern.cli import main as cli_main  # noqa: E402
from retrocore.pattern import catalog, web  # noqa: E402
from retrocore.pattern.motifs import MOTIFS  # noqa: E402

SMALL = {"png_width": 64, "pixel_sizes": "16,32"}


def _call(fn, settings: dict) -> dict:
    return json.loads(fn(json.dumps(settings)))


def _files(res: dict) -> dict:
    return {f["name"]: base64.b64decode(f["data"]) for f in res["files"]}


def test_html_is_up_to_date_and_embeds_sources():
    assert build_pattern_web.main(["--check"]) == 0, "python tools/build_pattern_web.py で作り直してください"
    html = build_pattern_web.build()
    for key in ("__PY_SOURCES__", "__SETTINGS_SPEC__", "__PYODIDE_VERSION__", "__BUILD_ID__"):
        assert key not in html
    sources = build_pattern_web.python_sources()
    assert "retrocore/pattern/web.py" in sources and "retrocore/pattern/catalog.json" in sources
    assert "retrocore/pattern/colorways.json" in sources and "retrocore/sprite/palette.py" in sources
    assert not any(k.startswith("retrocore/still/") for k in sources)
    tag = '<script type="application/json" id="py-sources">'
    start = html.index(tag) + len(tag)
    assert json.loads(html[start:html.index("</script>", start)]) == sources
    assert build_pattern_web.build() == html


def test_other_apps_do_not_embed_pattern():
    import build_sprite_web
    import build_still_web
    for mod in (build_sprite_web, build_still_web):
        assert not any(k.startswith("retrocore/pattern/") for k in mod.python_sources())


def test_spec_groups_cover_every_motif_once():
    s = web.spec()
    keys = [k for g in s["groups"] for k in g["keys"]]
    assert sorted(keys) == sorted(MOTIFS) and len(keys) == len(set(keys))
    labels = [g["label"] for g in s["groups"]]
    assert labels[0] == "和柄（日本）" and web.OTHER_GROUP not in labels
    cat = catalog.load_catalog()
    for g in s["groups"]:
        for k in g["keys"]:
            assert g["label"] == next(lb for lb, p in web.REGION_GROUPS if cat[k]["region"].startswith(p))
    assert s["default_preset"] == "ai" and len(s["colorways"]) >= 30


@pytest.mark.parametrize("extra, cli", [
    ({"color_mode": "preset", "preset": "shu"}, ["--preset", "shu"]),
    ({"color_mode": "colors", "colors": ["#203040", "#e0d0a0"]}, ["--colors", "#203040,#e0d0a0"]),
])
def test_pattern_matches_cli(tmp_path, extra, cli):
    res = _call(web.pattern_for_web, {"motif": "asanoha", "out": "a", **SMALL, **extra})
    assert res["ok"], res
    cli_main(["asanoha", "--out", str(tmp_path / "a"), "--png-width", "64", "--pixel-sizes", "16,32"] + cli)
    files = _files(res)
    assert sorted(files) == sorted(p.name for p in tmp_path.iterdir())
    for name, data in files.items():
        assert (tmp_path / name).read_bytes() == data, name
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(res["zip"]))) as z:
        assert sorted(z.namelist()) == sorted(f"a/{n}" for n in files)
    assert res["sheet_svg"].encode() == files["a_sheet.svg"]


def test_palette_matches_cli(tmp_path):
    gpl = tmp_path / "p.gpl"
    gpl.write_text("GIMP Palette\nName: p\n#\n 10  20  30\n200 180 160\n 90  60  40\n240 240 230\n", encoding="utf-8")
    pal = json.loads(web.palette_read_for_web(gpl.read_bytes(), "p.gpl"))
    assert pal["ok"] and pal["pick"] == [0, 3]
    for pick, cli in ((None, []), ([2, 1], ["--pick", "2,1"])):
        res = _call(web.pattern_for_web, {"motif": "ichimatsu", "out": "c", **SMALL, "color_mode": "palette",
                                          "palette": pal["colors"], "palette_name": "p.gpl", "pick": pick})
        assert res["ok"], res
        out = tmp_path / "cli"
        cli_main(["ichimatsu", "--out", str(out / "c"), "--png-width", "64", "--pixel-sizes", "16,32",
                  "--palette", str(gpl)] + cli)
        for name, data in _files(res).items():
            assert (out / name).read_bytes() == data, name
    bad = json.loads(web.palette_read_for_web(b"xx", "p.txt"))
    assert not bad["ok"] and bad["error"]


def test_colorways_zip_matches_cli(tmp_path):
    settings = {"motif": "shippo", **SMALL, "keys": ["sumi", "ai"], "custom": "#102030,#f0e0d0,夜 // 注記\n",
                "swap": True, "paper": 256, "paper_repeat": 2, "paper_format": "png"}
    res = _call(web.colorways_for_web, settings)
    assert res["ok"], res
    assert res["count"] == 6 and res["zip_name"] == "shippo_colorways.zip"
    (tmp_path / "cw.txt").write_text("#102030,#f0e0d0,夜 // 注記\n", encoding="utf-8")
    folder = tmp_path / "shippo_colorways"
    cli_main(["shippo", "--png-width", "64", "--pixel-sizes", "16,32", "--colorways", "sumi,ai", "--colorways-file",
              str(tmp_path / "cw.txt"), "--swap", "--paper", "256", "--paper-repeat", "2", "--zip", "--out", str(folder)])
    assert (tmp_path / "shippo_colorways.zip").read_bytes() == base64.b64decode(res["zip"])
    assert (folder / "preview.png").read_bytes() == base64.b64decode(res["preview"])


def test_errors_are_friendly():
    r = _call(web.pattern_for_web, {"motif": "nope"})
    assert not r["ok"] and "文様" in r["error"] and "detail" not in r
    r = _call(web.pattern_for_web, {"motif": "asanoha", "pixel_sizes": "20"})
    assert not r["ok"] and r["error"]
    r = _call(web.pattern_for_web, {"motif": "asanoha", "color_mode": "palette"})
    assert not r["ok"] and "パレット" in r["error"]
    r = _call(web.colorways_for_web, {"motif": "asanoha", "keys": []})
    assert not r["ok"] and "配色" in r["error"]
    r = _call(web.pattern_for_web, {"motif": "asanoha", "density": "1.5"})
    assert not r["ok"] and "整数" in r["error"]


def test_out_name_is_safe():
    assert web.out_name({"out": ' a/b:c '}, "x") == "a_b_c"
    assert web.out_name({"out": "  "}, "x") == "x"


def test_thumbs_for_every_motif():
    r = json.loads(web.thumbs_for_web(json.dumps(["#000000", "#ffffff"])))
    assert r["ok"] and sorted(r["thumbs"]) == sorted(MOTIFS)
    assert all(v.startswith("<svg") for v in r["thumbs"].values())
