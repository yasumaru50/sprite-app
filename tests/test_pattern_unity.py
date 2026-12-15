"""Pattern App の lilToon のマテリアル集（`retrocore/pattern/unity.py`・CLI の --liltoon）のテスト。"""

import gzip
import io
import json
import re
import tarfile

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from retrocore.pattern import PatternError, PatternSettings
from retrocore.pattern.colorways import make_colorway_pack, select_colorways
from retrocore.pattern.unity import (LILTOON_SHADER_GUID, asset_guid, folder_meta, liltoon_material, read_unitypackage,
                                     texture_meta, unitypackage)

SMALL = dict(png_width=64, pixel_sizes=(16,))
ROOT = "Assets/PatternMaterials/Shippo"


def _pack(**kw):
    s = PatternSettings("shippo", textures=(64, 128), **SMALL)
    return make_colorway_pack(s, select_colorways("ai,shu,kin"), paper=None, liltoon=True, **kw)


def _guid_refs(mat: bytes) -> dict[str, str]:
    """マテリアルのテクスチャの名前 → GUID（空のときは無い）。"""
    text = mat.decode("utf-8")
    return dict(re.findall(r"- (_\w+):\n        m_Texture: \{fileID: 2800000, guid: ([0-9a-f]{32})", text))


def test_guid_is_stable_and_hex():
    g = asset_guid("Assets/A/b.png")
    assert g == asset_guid("Assets/A/b.png") and re.fullmatch(r"[0-9a-f]{32}", g)
    assert g != asset_guid("Assets/A/c.png")


def test_texture_meta_kinds():
    color = texture_meta("0" * 32, "color", 1024).decode()
    normal = texture_meta("0" * 32, "normal", 1024).decode()
    mask = texture_meta("0" * 32, "mask", 1024).decode()
    assert "textureType: 0" in color and "sRGBTexture: 1" in color
    assert "textureType: 1" in normal and "sRGBTexture: 0" in normal
    assert "textureType: 0" in mask and "sRGBTexture: 0" in mask
    for t in (color, normal, mask):
        assert "maxTextureSize: 1024" in t and "wrapU: 0" in t and "streamingMipmaps: 1" in t


def test_material_text():
    mat = liltoon_material("x", main="a" * 32, normal="b" * 32).decode()
    assert f"guid: {LILTOON_SHADER_GUID}" in mat and "m_Name: x" in mat
    assert "- _UseBumpMap: 1" in mat and "- _lilToonVersion: 45" in mat
    assert "_UseMain2ndTex" not in mat
    rec = liltoon_material("y", main="a" * 32, color=(255, 0, 0), color2nd=(0, 0, 255), mask="c" * 32).decode()
    assert "- _UseMain2ndTex: 1" in rec and "_UseBumpMap" not in rec
    assert "- _Color: {r: 1, g: 0, b: 0, a: 1}" in rec and "- _Color2nd: {r: 0, g: 0, b: 1, a: 1}" in rec


def test_unitypackage_layout_and_same_bytes():
    assets = [("Assets/T", None, folder_meta(asset_guid("Assets/T")))]
    data = unitypackage(assets)
    assert data == unitypackage(assets)                      # 日時を固定しているので同じバイト列
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data))) as tar:
        names = sorted(m.name for m in tar.getmembers())
    g = asset_guid("Assets/T")
    assert names == [g, f"{g}/asset.meta", f"{g}/pathname"]
    with pytest.raises(ValueError):
        unitypackage([("Assets/T", None, folder_meta("1" * 32))])


def test_pack_liltoon():
    pack = _pack()
    data = pack.files["liltoon/shippo_liltoon.unitypackage"]
    pkg = read_unitypackage(data)
    mats = sorted(p for p in pkg if p.endswith(".mat"))
    assert mats == [f"{ROOT}/Materials/shippo_{n}.mat" for n in ("00_recolor", "01_ai", "02_shu", "03_kin")]
    guid_of = {d["guid"]: p for p, d in pkg.items()}
    for p in mats:
        refs = _guid_refs(pkg[p]["asset"])
        assert all(g in guid_of for g in refs.values())          # 参照するテクスチャが全部パッケージにある
        assert guid_of[refs["_BumpMap"]] == f"{ROOT}/Textures/shippo_normal.png"
        assert f"guid: {pkg[p]['guid']}" in pkg[p]["meta"].decode()
    ai = _guid_refs(pkg[f"{ROOT}/Materials/shippo_01_ai.mat"]["asset"])
    assert pkg[guid_of[ai["_MainTex"]]]["asset"] == pack.files["texture/128/01_ai.png"]    # いちばん大きいテクスチャ
    rec = _guid_refs(pkg[f"{ROOT}/Materials/shippo_00_recolor.mat"]["asset"])
    assert guid_of[rec["_Main2ndBlendMask"]] == f"{ROOT}/Textures/shippo_mask.png"
    assert "textureType: 1" in pkg[f"{ROOT}/Textures/shippo_normal.png"]["meta"].decode()
    assert pkg[f"{ROOT}/Textures/shippo_normal.png"]["asset"] == pack.files["texture/128/normal.png"]
    # 色替え用のマスクで地と柄の色を混ぜると、配色ごとの色のテクスチャとほぼ同じ
    mask = np.asarray(Image.open(io.BytesIO(pkg[f"{ROOT}/Textures/shippo_mask.png"]["asset"])), float) / 255
    c = pack.info["colorways"][1]
    g, f = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) for h in (c["ground"], c["figure"]))
    mixed = g + (f - g) * mask[..., None]
    color = np.asarray(Image.open(io.BytesIO(pack.files["texture/128/02_shu.png"])), float)
    assert np.abs(mixed - color).max() <= 2
    assert pack.info["settings"]["liltoon"] == {"size": 128, "root": ROOT, "materials": 4}
    assert "liltoon/shippo_liltoon.unitypackage" in pack.info["files"]
    assert "lilToon の設定済みマテリアル" in pack.files["description.md"].decode("utf-8")
    assert "README.txt" in "".join(pkg)
    assert data == _pack().files["liltoon/shippo_liltoon.unitypackage"]


def test_pack_liltoon_folder_name():
    pkg = read_unitypackage(_pack(liltoon_root="MyShop").files["liltoon/shippo_liltoon.unitypackage"])
    assert all(p.startswith("Assets/MyShop") for p in pkg)


@pytest.mark.parametrize("kw,root", [(dict(), "PatternMaterials"), (dict(normal_dx=True), "PatternMaterials"),
                                     (dict(textures=(64,)), "My Shop"), (dict(textures=(64,)), "和柄")])
def test_pack_liltoon_errors(kw, root):
    s = PatternSettings("shippo", **SMALL, **kw)
    if "textures" not in kw:
        s.textures = (64,) if kw else ()
    with pytest.raises(PatternError):
        make_colorway_pack(s, select_colorways("ai,shu"), paper=None, liltoon=True, liltoon_root=root)


def test_cli_liltoon(tmp_path, capsys):
    out = tmp_path / "七宝"
    assert cli_main(["shippo", "--colorways", "ai,shu", "--texture", "64", "--liltoon", "--liltoon-folder", "Wagara",
                     "--paper", "0", "--out", str(out), "--png-width", "64", "--pixel-sizes", "16"]) == 0
    assert "lilToon のマテリアル 3 個" in capsys.readouterr().out
    pkg = read_unitypackage((out / "liltoon" / "shippo_liltoon.unitypackage").read_bytes())
    assert "Assets/Wagara/Shippo/Materials/shippo_02_shu.mat" in pkg
    info = json.loads((out / "colorways.json").read_text(encoding="utf-8"))
    assert info["settings"]["liltoon"]["materials"] == 3
    assert cli_main(["shippo", "--texture", "64", "--liltoon", "--out", str(tmp_path / "x")]) == 2
