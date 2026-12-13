"""Still App の作り方の記録（retrocore/still/record.py、CLI の --record、画面の「作り方の記録を保存（ZIP）」）のテスト。"""

import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from apps.still import cli
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.still import record as record_mod
from retrocore.still.convert import ITEMS, convert_still_bytes, record_for_web, spec
from synth_still import enlarge_scene, make_scene


@pytest.fixture(scope="module")
def scene_png(tmp_path_factory):
    path = tmp_path_factory.mktemp("still_record") / "scene.png"
    Image.fromarray(enlarge_scene(make_scene(), seed=2)).save(path)
    return path


def _run(src: Path, out: Path, *extra: str) -> int:
    return cli.main([str(src), "--out", str(out), "-q", *extra])


def test_cli_record_writes_picture_and_text(scene_png, tmp_path):
    assert _run(scene_png, tmp_path / "scene", "--record") == 0
    png = (tmp_path / "scene.png").read_bytes()
    rec_png, rec_txt = tmp_path / "scene_record.png", tmp_path / "scene_record.txt"
    text = rec_txt.read_text(encoding="utf-8")
    # 元の絵と仕上がりの指紋・初めの設定・工程・パレットが入る
    assert hashlib.sha256(scene_png.read_bytes()).hexdigest() in text
    assert hashlib.sha256(png).hexdigest() in text
    assert "■ 工程（した順）" in text and "マス目を探し" in text
    info = json.loads((tmp_path / "scene.json").read_text(encoding="utf-8"))
    for p in info["palette"]:
        assert p["hex"] in text
    with Image.open(rec_png) as im:
        assert im.mode == "RGB"
        a = np.asarray(im)
    # 仕上がりの色が記録の絵の中にある（色見本）
    for p in info["palette"]:
        assert np.any(np.all(a == np.array(p["rgb"], np.uint8), axis=-1))


def test_cli_without_record_writes_no_record(scene_png, tmp_path):
    assert _run(scene_png, tmp_path / "scene") == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["scene.json", "scene.png"]


def test_record_does_not_change_outputs(scene_png, tmp_path):
    """--record を付けても、仕上がりの PNG・JSON は付けないときと同じバイト列。"""
    assert _run(scene_png, tmp_path / "a") == 0
    assert _run(scene_png, tmp_path / "b", "--record") == 0
    assert (tmp_path / "a.png").read_bytes() == (tmp_path / "b.png").read_bytes()
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


@pytest.mark.parametrize("extra, settings", [
    ([], {}),
    (["--mode", "photo", "--width", "30", "--aspect", "16:9", "--outline"],
     {"mode": "photo", "width": 30, "aspect": [16, 9], "outline": True}),
    (["--width", "40", "--crop", "20,10,300,200", "--canvas", "48x32", "--dither", "2x2"],
     {"width": 40, "crop": [20, 10, 300, 200], "canvas": [48, 32], "dither": "2x2"}),
])
def test_web_zip_equals_cli_files(scene_png, tmp_path, extra, settings):
    """画面の ZIP の中身は、CLI（--record）が書いたファイルとバイト単位で同じ。2 回作っても同じ ZIP。"""
    assert _run(scene_png, tmp_path / "scene", "--record", *extra) == 0
    res = json.loads(record_for_web(scene_png.read_bytes(), scene_png.name, json.dumps(settings)))
    assert res["ok"], res
    assert res["name"] == "scene_record.zip"
    data = base64.b64decode(res["zip_base64"])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        assert names == ["scene.png", "scene.json", "scene_record.png", "scene_record.txt"]
        for n in names:
            assert z.read(n) == (tmp_path / n).read_bytes(), n
    again = json.loads(record_for_web(scene_png.read_bytes(), scene_png.name, json.dumps(settings)))
    assert again["zip_base64"] == res["zip_base64"]


def test_web_record_error_is_message(scene_png):
    res = json.loads(record_for_web(scene_png.read_bytes(), scene_png.name, json.dumps({"max_size": [30, 30]})))
    assert not res["ok"] and "上限" in res["error"]


def test_record_lists_changed_items_and_palette_name(scene_png, tmp_path):
    pal = tmp_path / "four.hex"
    pal.write_text("101018\n5a96e5\nc7b38b\nf0f0f0\n", encoding="utf-8")
    assert _run(scene_png, tmp_path / "p", "--record", "--colors", "8", "--palette", str(pal)) == 0
    text = (tmp_path / "p_record.txt").read_text(encoding="utf-8")
    assert "色数: 16 → 8" in text
    assert "読み込んだパレット: four.hex（4 色" in text
    assert "読み込んだパレット（4 色）のいちばん近い色に置き換えた" in text


def test_record_without_changes_says_so(scene_png):
    out = convert_still_bytes(scene_png.read_bytes(), scene_png.name)
    text = record_mod.make_record(scene_png.read_bytes(), out)["text"]
    assert "変えた項目: なし" in text
    assert text.count("\n    ") >= len(ITEMS) - 3   # 項目の値（比率が元のままなら切る位置は書かない）


def test_shrink_averages_blocks_and_pads_edges():
    a = np.zeros((5, 7, 3), np.uint8)
    a[:, :, 0] = np.arange(7, dtype=np.uint8) * 10
    small, f = record_mod.shrink(a, limit=3)
    assert f == 3 and small.shape == (2, 3, 3)
    assert small[0, :, 0].tolist() == [10, 40, 60]   # 最後の列は端の画素（60）を伸ばして埋めた
    same, f1 = record_mod.shrink(a, limit=10)
    assert f1 == 1 and same is a


def test_encode_rgb_png_round_trip():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (9, 13, 3), dtype=np.uint8)
    with Image.open(io.BytesIO(record_mod.encode_rgb_png(a))) as im:
        assert np.array_equal(np.asarray(im.convert("RGB")), a)


def test_item_names_cover_items_and_go_to_web_spec():
    assert list(record_mod.ITEM_NAMES) == list(ITEMS)
    assert spec()["item_names"] == record_mod.ITEM_NAMES


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_record_has_no_int64_index_arrays(scene_png):
    """32 ビット（Pyodide）のつもりでも作れて、中身は同じ。"""
    settings = json.dumps({"mode": "photo", "width": 30, "aspect": [16, 9]})
    expected = record_for_web(scene_png.read_bytes(), scene_png.name, settings)
    with emulate_int32():
        got = record_for_web(scene_png.read_bytes(), scene_png.name, settings)
    assert got == expected


def test_cli_record_uses_input_read_before_writing(scene_png, tmp_path):
    """出力が入力と同じ名前（入力を上書きする）でも、記録の元の絵の指紋は書き出す前の入力のもの。"""
    src = tmp_path / "scene.png"
    src.write_bytes(scene_png.read_bytes())
    assert _run(src, tmp_path / "scene", "--record") == 0
    text = (tmp_path / "scene_record.txt").read_text(encoding="utf-8")
    assert hashlib.sha256(scene_png.read_bytes()).hexdigest() in text
