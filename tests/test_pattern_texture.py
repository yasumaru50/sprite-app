"""Pattern App の 3D 用の生地のテクスチャ（`retrocore/pattern/texture.py`・CLI の --texture）のテスト。"""

import io
import json
import math

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from retrocore.pattern import PatternError, PatternSettings, make_pattern
from retrocore.pattern.colorways import make_colorway_pack, select_colorways
from retrocore.pattern.motifs import MOTIFS
from retrocore.pattern.texture import (TextureError, fit_repeat, height_field, make_shape_maps, make_textures,
                                       normal_from_height, texture_rgb, validate_sizes)

COLORS = ((31, 58, 95), (244, 239, 228))
SMALL = dict(png_width=64, pixel_sizes=(16,))


def _vec(key):
    m = MOTIFS[key]
    return m.vector(512.0, (m.default_line or 0) * 512 / 100, m.default_density)


def _png(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(data)))


def _seam_ok(arr: np.ndarray) -> bool:
    """右の端と左の端、下の端と上の端の差が、中の隣り合う列・行の差と同じ程度か（つなぎ目が無いか）。"""
    a = arr.astype(np.float64)
    if a.ndim == 2:
        a = a[..., None]
    for axis in (0, 1):
        inner = np.abs(np.diff(a, axis=axis)).mean(axis=tuple(i for i in range(a.ndim) if i != axis))
        last = np.take(a, -1, axis=axis)
        first = np.take(a, 0, axis=axis)
        seam = np.abs(last - first).mean()
        if seam > np.percentile(inner, 99) * 1.5 + 1:
            return False
    return True


# ---- 並べる数 ----

def test_fit_repeat_square_and_hex():
    assert fit_repeat(512, 512) == (1, 1, 0.0)
    assert fit_repeat(512, 512, min_repeat=3) == (3, 3, 0.0)
    for key in ("asanoha", "uroko", "bishamon"):
        w, h, _ = _vec(key)
        nx, ny, stretch = fit_repeat(w, h)
        assert stretch <= 1.5, key
        assert abs(nx * w / (ny * h) - 1) * 100 == pytest.approx(stretch, abs=0.05)


# ---- 色・ハイト・ノーマル ----

@pytest.mark.parametrize("key", ["seigaiha", "asanoha", "uroko"])
def test_maps_are_square_and_seamless(key):
    vec = _vec(key)
    nx, ny, _ = fit_repeat(vec[0], vec[1])
    color = texture_rgb(vec, COLORS, 128, nx, ny)
    h = height_field(vec, 128, nx, ny)
    nm = normal_from_height(h)
    assert color.shape == (128, 128, 3) and h.shape == (128, 128) and nm.shape == (128, 128, 3)
    assert 0 <= h.min() and h.max() <= 1
    for arr in (color, np.round(h * 255), nm):
        assert _seam_ok(arr), key


def test_height_raises_the_figure():
    vec = _vec("ichimatsu")
    color = texture_rgb(vec, COLORS, 128, 1, 1)
    figure = np.all(color == COLORS[1], axis=-1)
    ground = np.all(color == COLORS[0], axis=-1)
    h = height_field(vec, 128, 1, 1)
    assert h[figure].mean() > 0.8 and h[ground].mean() < 0.2
    sunk = height_field(vec, 128, 1, 1, sunken=True)
    assert sunk[figure].mean() < 0.2 and sunk[ground].mean() > 0.8


def test_thin_lines_reach_full_height():
    """細い線の文様（麻の葉）も、柄の高さが 1 近くまで届く（ぼかしで低くならない）。"""
    vec = _vec("asanoha")
    nx, ny, _ = fit_repeat(vec[0], vec[1])
    h = height_field(vec, 256, nx, ny)
    assert np.percentile(h, 99.5) == pytest.approx(1.0)


def test_normal_directions():
    flat = normal_from_height(np.zeros((8, 8)))
    assert np.all(flat == [128, 128, 255])
    ramp_x = np.tile(np.linspace(0, 1, 64), (64, 1))          # 右ほど高い → 法線は左（赤が小さい）
    n = normal_from_height(ramp_x, strength=10)[32, 32]
    assert n[0] < 128 and n[1] == 128
    ramp_down = ramp_x.T                                      # 下ほど高い → OpenGL（緑 = 上）では緑が大きい
    assert normal_from_height(ramp_down, strength=10)[32, 32, 1] > 128
    assert normal_from_height(ramp_down, strength=10, directx=True)[32, 32, 1] < 128
    weak = normal_from_height(ramp_x, strength=5)[32, 32, 0]
    assert n[0] < weak < 128


def test_same_look_at_every_size():
    """ぼかしと深さはテクスチャの幅に対する割合なので、512 と 1024 で同じ見た目（縮めるとほぼ同じ）。"""
    vec = _vec("seigaiha")
    small = height_field(vec, 256, 1, 1)
    big = height_field(vec, 512, 1, 1)
    down = big.reshape(256, 2, 256, 2).mean(axis=(1, 3))
    assert np.abs(down - small).mean() < 0.03
    ns, nb = normal_from_height(small), normal_from_height(big)
    nb_down = nb.astype(np.float64).reshape(256, 2, 256, 2, 3).mean(axis=(1, 3))
    assert np.abs(nb_down - ns).mean() < 6


def test_validate_sizes():
    assert validate_sizes([1024, 2048]) == (1024, 2048)
    for bad in ([], [32], [8192], [512, 512]):
        with pytest.raises(TextureError):
            validate_sizes(bad)


def test_make_textures_files():
    files, info = make_textures(_vec("uroko"), COLORS, sizes=(64, 128))
    assert sorted(files) == ["128/color.png", "128/height.png", "128/normal.png",
                             "64/color.png", "64/height.png", "64/normal.png", "preview.png"]
    assert _png(files["128/color.png"]).shape == (128, 128, 3)
    assert _png(files["128/height.png"]).shape == (128, 128)          # 灰色 1 チャンネル
    assert _png(files["64/normal.png"]).shape == (64, 64, 3)
    assert _png(files["preview.png"]).ndim == 3
    assert info["tiles"] == [6, 7] and info["normal"] == "opengl" and info["relief"] == "raised"


# ---- make_pattern・色違いのまとめ・CLI ----

def test_make_pattern_with_textures():
    res = make_pattern(PatternSettings("seigaiha", textures=(64,), normal_dx=True, **SMALL), "x")
    for k in ("_tex64_color.png", "_tex64_normal.png", "_tex64_height.png", "_tex_preview.png"):
        assert k in res.files and "x" + k in res.info["files"]
    assert res.info["texture"]["normal"] == "directx"
    assert "_tex64_color.png" not in make_pattern(PatternSettings("seigaiha", **SMALL), "x").files


@pytest.mark.parametrize("kw", [dict(textures=(16,)), dict(textures=(64,), texture_repeat=0),
                                dict(textures=(64,), normal_strength=0)])
def test_make_pattern_texture_errors(kw):
    with pytest.raises(PatternError):
        make_pattern(PatternSettings("ichimatsu", **SMALL, **kw))


def test_pack_shares_shape_maps():
    s = PatternSettings("shippo", textures=(64, 128), **SMALL)
    pack = make_colorway_pack(s, select_colorways("ai,shu,kin"), paper=None)
    tex = [k for k in pack.files if k.startswith("texture/")]
    assert sorted(tex) == sorted([f"texture/{z}/{n}" for z in (64, 128)
                                  for n in ("normal.png", "height.png", "01_ai.png", "02_shu.png", "03_kin.png")])
    assert "texture_preview.png" in pack.files and "texture_preview.png" in pack.info["files"]
    assert pack.info["settings"]["texture"]["sizes"] == [64, 128]
    assert pack.info["colorways"][1]["files"]["texture_128"] == "texture/128/02_shu.png"
    one = make_pattern(PatternSettings("shippo", textures=(64,), colors=("#f4efe4", "#b8352c"), **SMALL), "x")
    assert one.files["_tex64_normal.png"] == pack.files["texture/64/normal.png"]     # 形は配色によらない
    assert one.files["_tex64_color.png"] == pack.files["texture/64/02_shu.png"]
    desc = pack.files["description.md"].decode("utf-8")
    assert "lilToon" in desc and "ノーマルマップ" in desc


def test_cli_texture(tmp_path, capsys):
    out = tmp_path / "鱗"
    assert cli_main(["uroko", "--texture", "64", "--texture-repeat", "2", "--normal-strength", "2", "--sunken",
                     "--out", str(out), "--png-width", "64", "--pixel-sizes", "16"]) == 0
    info = json.loads((tmp_path / "鱗.json").read_text(encoding="utf-8"))
    assert info["texture"]["strength"] == 2 and info["texture"]["relief"] == "sunken"
    assert info["texture"]["tiles"][0] >= 2
    assert (tmp_path / "鱗_tex64_normal.png").exists() and (tmp_path / "鱗_tex_preview.png").exists()
    assert "生地のテクスチャ" in capsys.readouterr().out
    folder = tmp_path / "pack"
    assert cli_main(["seigaiha", "--colorways", "ai,sumi", "--texture", "64", "--paper", "0", "--out", str(folder),
                     "--png-width", "64", "--pixel-sizes", "16"]) == 0
    assert (folder / "texture" / "64" / "02_sumi.png").exists() and (folder / "texture" / "64" / "height.png").exists()


@pytest.mark.parametrize("argv", [["seigaiha", "--texture", "32"], ["seigaiha", "--texture", "a"],
                                  ["seigaiha", "--texture", "64", "--texture-repeat", "13"]])
def test_cli_texture_errors(tmp_path, argv):
    assert cli_main(argv + ["--out", str(tmp_path / "x")]) == 2
