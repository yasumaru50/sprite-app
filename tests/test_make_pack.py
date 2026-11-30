"""売るための素材パックを作る道具（tools/make_pack.py）。

入力は Godot のサンプルの絵と JSON（apps/sprite/godot_sample/sprites/。合成した絵を CLI で変換したもの）。
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPRITES = ROOT / "apps" / "sprite" / "godot_sample" / "sprites"
sys.path.insert(0, str(ROOT / "tools"))

import make_pack as M  # noqa: E402

PACK = {"name": "Test Pack", "name_ja": "テストのパック", "slug": "test_pack", "author": "Tester",
        "contact": "https://example.com/shop", "series": "Test Series", "date": "2026-12-01", "version": "1.0"}
SHEET = "hero_anims_22x28_8f.json"


@pytest.fixture()
def base(tmp_path):
    src = tmp_path / "out"
    shutil.copytree(SPRITES, src)
    # 1 つの動きのシート（animations が無い JSON）の代わり
    info = json.loads((src / SHEET).read_text(encoding="utf-8"))
    del info["animations"]
    (src / "candle.json").write_text(json.dumps(info), encoding="utf-8")
    (src / "candle.gif").write_bytes(b"GIF89a-test")
    return tmp_path


def _cfg(base: Path, **over) -> Path:
    cfg = {"pack": PACK,
           "items": [{"json": "out/props_items.json", "names": ["barrel", "crate", "basket", "sack"], "free": ["barrel", "sack"]}],
           "sheets": [{"json": f"out/{SHEET}", "name": "hero"},
                      {"json": "out/candle.json", "name": "candle", "gif": "out/candle.gif", "free": True}]}
    cfg.update(over)
    path = base / "pack.json"
    path.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    return path


def _tree(folder: Path) -> list[str]:
    return sorted(str(p.relative_to(folder)).replace("\\", "/") for p in folder.rglob("*") if p.is_file())


def test_free_and_full_folders(base):
    made = M.build(_cfg(base))
    assert [p.name for p in made] == ["test_pack_free", "test_pack_free.zip", "test_pack_full", "test_pack_full.zip"]
    common = ["LICENSE.txt", "LICENSE_ja.txt", "README.txt", "godot/items.gd", "godot/sprite_sheet.gd", "items/items.json",
              "preview_4x.png"]
    assert _tree(base / "test_pack_full") == sorted(common + [
        "items/barrel.png", "items/basket.png", "items/crate.png", "items/sack.png",
        "sheets/candle.gif", "sheets/candle.json", "sheets/candle.png", "sheets/hero.json", "sheets/hero.png"])
    assert _tree(base / "test_pack_free") == sorted(common + [
        "items/barrel.png", "items/sack.png", "sheets/candle.gif", "sheets/candle.json", "sheets/candle.png"])
    # 素材の PNG は元のファイルのまま（拡大・色の変更なし）
    assert (base / "test_pack_full" / "items" / "crate.png").read_bytes() == (SPRITES / "props_item02.png").read_bytes()
    assert (base / "test_pack_full" / "sheets" / "hero.png").read_bytes() == (SPRITES / "hero_anims_22x28_8f.png").read_bytes()
    free = json.loads((base / "test_pack_free" / "items" / "items.json").read_text(encoding="utf-8"))
    src = json.loads((SPRITES / "props_items.json").read_text(encoding="utf-8"))
    assert free["kind"] == "sprite_items" and free["count"] == 2
    assert [it["image"] for it in free["items"]] == ["barrel.png", "sack.png"]
    assert free["items"][1]["pivot"] == src["items"][3]["pivot"] and "source" not in free["items"][0]
    readme = (base / "test_pack_free" / "README.txt").read_text(encoding="utf-8")
    assert readme.startswith("テストのパック（無料版）\nTest Pack (free version)") and "- sack (" in readme


def test_sheet_json(base):
    M.build(_cfg(base))
    hero = json.loads((base / "test_pack_full" / "sheets" / "hero.json").read_text(encoding="utf-8"))
    src = json.loads((SPRITES / SHEET).read_text(encoding="utf-8"))
    assert hero["image"] == "hero.png" and hero["animations"] == src["animations"] and hero["frames"] == src["frames"]
    assert "source" not in hero and "skipped" not in hero
    candle = json.loads((base / "test_pack_full" / "sheets" / "candle.json").read_text(encoding="utf-8"))
    assert candle["animations"] == {"candle": {"frames": list(range(8)), "duration_ms": 150, "loop": src["loop"], "row": 0}}


def test_license_is_filled(base):
    M.build(_cfg(base))
    ja = (base / "test_pack_full" / "LICENSE_ja.txt").read_text(encoding="utf-8")
    en = (base / "test_pack_full" / "LICENSE.txt").read_text(encoding="utf-8")
    assert ja.startswith("テストのパック 利用規約\n作者：Tester（https://example.com/shop）\n版：1.0（2026-12-01）")
    assert "「Test Series by Tester」" in ja and "https://example.com/shop までご相談" in ja
    assert en.startswith("Test Pack License\nAuthor: Tester (https://example.com/shop)\nVersion: 1.0 (2026-12-01)")
    assert '"Test Series by Tester"' in en
    assert not M.PLACEHOLDER_RE.search(ja) and not M.PLACEHOLDER_RE.search(en)
    assert (base / "test_pack_free" / "LICENSE.txt").read_text(encoding="utf-8") == en   # 無料版も同じ規約


def test_unknown_placeholder_is_an_error(base):
    (base / "lic.txt").write_text("［パック名］ ［新しい所］", encoding="utf-8")
    with pytest.raises(M.PackError, match="新しい所"):
        M.build(_cfg(base, license_ja="lic.txt"))


def test_preview_is_whole_number_scale(base):
    M.build(_cfg(base, preview={"scale": 3, "background": "none", "gap": 2}))
    full = base / "test_pack_full"
    assert not (full / "preview_4x.png").exists()
    a = np.asarray(Image.open(full / "preview_3x.png").convert("RGBA"))
    assert a.shape[0] % 3 == 0 and a.shape[1] % 3 == 0
    small = a[::3, ::3]
    assert np.array_equal(small.repeat(3, 0).repeat(3, 1), a)   # 3×3 ごとに同じ色（ぼかしなし）
    assert small[0, 0, 3] == 0                                   # 透明の背景
    colors = {tuple(c) for c in small.reshape(-1, 4) if c[3]}
    src = {tuple(c) for c in np.asarray(Image.open(SPRITES / "props_item01.png").convert("RGBA")).reshape(-1, 4) if c[3]}
    assert src <= colors                                          # 新しい色を作らない（素材の色だけ）


def test_zip_is_the_same_each_time(base, tmp_path):
    cfg = _cfg(base)
    M.build(cfg)
    first = (base / "test_pack_full.zip").read_bytes()
    M.build(cfg, tmp_path / "again")
    assert (tmp_path / "again" / "test_pack_full.zip").read_bytes() == first
    with zipfile.ZipFile(io.BytesIO(first)) as z:
        names = z.namelist()
        assert all(n.startswith("test_pack_full/") for n in names)
        assert z.read("test_pack_full/items/crate.png") == (SPRITES / "props_item02.png").read_bytes()
        assert {i.date_time for i in z.infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_godot_scripts(base):
    M.build(_cfg(base))
    for name, var in (("sprite_sheet.gd", "sheet_json"), ("items.gd", "items_json")):
        text = (base / "test_pack_full" / "godot" / name).read_text(encoding="utf-8")
        assert f'var {var} := ""' in text and "res://sprites/" not in text and "apps/sprite" not in text
        assert text.splitlines()[2].startswith("extends ")


@pytest.mark.parametrize("over, words", [
    ({"pack": {**PACK, "slug": "Test Pack"}}, "slug"),
    ({"pack": {k: v for k, v in PACK.items() if k != "contact"}}, "pack.contact"),
    ({"items": [{"json": "out/props_items.json", "names": ["a", "b"]}]}, "names は 2 個"),
    ({"items": [{"json": "out/props_items.json", "names": ["a", "b", "c", "d"], "free": ["x"]}]}, "names に無い名前"),
    ({"items": [{"json": "out/props_items.json", "names": ["a", "b", "c", "hero"]}]}, "名前が 2 つ"),
    ({"items": [{"json": "out/props_items.json", "names": ["a", "B", "c", "d"]}]}, "英小文字"),
    ({"items": [{"json": "out/props_items.json"}], "sheets": []}, "無料版に入る物がありません"),
    ({"sheets": [{"json": "out/props_items.json", "name": "x"}]}, "シートの JSON ではありません"),
    ({"preview": {"background": "gray"}}, "background"),
])
def test_config_errors(base, over, words):
    with pytest.raises(M.PackError, match=words):
        M.build(_cfg(base, **over))


def test_cli(base, capsys):
    assert M.main([str(_cfg(base)), "--out", str(base / "dist")]) == 0
    assert (base / "dist" / "test_pack_free.zip").exists()
    assert M.main([str(_cfg(base, pack={**PACK, "slug": "Bad Slug"}))]) == 2
    assert "エラー: pack.slug" in capsys.readouterr().err
