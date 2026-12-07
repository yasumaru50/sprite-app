"""Pattern App の色違いのまとめ（`retrocore/pattern/colorways.py`・CLI の --colorways）のテスト。"""

import io
import json
import zipfile

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.pattern import PatternError, PatternSettings, make_pattern
from retrocore.pattern.colorways import (LOW_CONTRAST, MAX_COLORWAYS, SETS, Colorway, contrast_ratio, load_colorways,
                                         make_colorway_pack, paper_image, parse_colorway_text, select_colorways,
                                         with_swapped, zip_pack)
from retrocore.pattern.convert import COLOR_PRESETS, hex_color, parse_color

SMALL = dict(png_width=64, pixel_sizes=(16, 32))


def _settings(key="ichimatsu"):
    return PatternSettings(key, **SMALL)


# ---- 配色の一覧 ----

def test_builtin_colorways_are_valid():
    table = load_colorways()
    assert len(table) >= 30
    for key, v in table.items():
        assert key.replace("_", "").isalnum() and key.islower()
        assert v["set"] in SETS and v["name"] and v["name_en"]
        g, f = parse_color(v["ground"]), parse_color(v["figure"])
        assert contrast_ratio(g, f) >= LOW_CONTRAST, key
    for key, (bg, fg, label) in COLOR_PRESETS.items():       # --preset と同じ色
        assert (table[key]["ground"], table[key]["figure"], table[key]["name"]) == (bg, fg, label)


def test_select_colorways():
    table = load_colorways()
    assert [c.key for c in select_colorways("all")] == list(table)
    wa = select_colorways("wa")
    assert wa and all(table[c.key]["set"] == "wa" for c in wa)
    assert [c.key for c in select_colorways("sumi, ai ,sumi")] == ["sumi", "ai"]
    assert [c.key for c in select_colorways("mint,modern")][0] == "mint"
    with pytest.raises(PatternError, match="知らない配色"):
        select_colorways("ai,nothing")
    with pytest.raises(PatternError):
        select_colorways(" , ")


def test_parse_colorway_text_and_swap():
    cws = parse_colorway_text("// 自分の配色\n#112233,#FFEEDD,夜 // 注記\n\n  #000000 , #ffffff  \n")
    assert cws == [Colorway("c01", (17, 34, 51), (255, 238, 221), "夜", "夜"),
                   Colorway("c02", (0, 0, 0), (255, 255, 255), "", "")]
    sw = with_swapped(cws)
    assert [c.key for c in sw] == ["c01", "c01_r", "c02", "c02_r"]
    assert (sw[1].ground, sw[1].figure) == (cws[0].figure, cws[0].ground) and sw[1].name == "夜（入れ替え）"
    for bad in ("#112233", "#112233,#445566,a,b", "112,#445566", "// だけ\n"):
        with pytest.raises(PatternError):
            parse_colorway_text(bad)


def test_contrast_ratio():
    assert contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21)
    assert contrast_ratio((90, 90, 90), (90, 90, 90)) == pytest.approx(1)


# ---- まとめ ----

def test_pack_matches_single_outputs():
    cws = select_colorways("ai,shu,mint")
    pack = make_colorway_pack(_settings("asanoha"), cws, paper=512, paper_repeat=2)
    for i, c in enumerate(cws):
        stem = f"{i + 1:02d}_{c.key}"
        one = make_pattern(PatternSettings("asanoha", colors=(hex_color(c.ground), hex_color(c.figure)), **SMALL), stem)
        assert pack.files[f"svg/{stem}.svg"] == one.files[".svg"]
        assert pack.files[f"png/{stem}.png"] == one.files[".png"]
        assert pack.files[f"pixel/32/{stem}.png"] == one.files["_32.png"]
        assert f"pixel/16/{stem}.png" not in pack.files          # 麻の葉の 16 px は作らない
        paper = np.asarray(Image.open(io.BytesIO(pack.files[f"paper/{stem}.png"])))
        assert paper.shape == (512, 512, 3)
    assert any("16 px" in w for w in pack.warnings)
    info = json.loads(pack.files["colorways.json"])
    assert info["kind"] == "colorways" and info["motif"] == "asanoha"
    assert [e["no"] for e in info["colorways"]] == [1, 2, 3]
    assert info["colorways"][1]["ground"] == "#f4efe4" and info["colorways"][1]["files"]["paper"] == "paper/02_shu.png"
    assert info["settings"]["paper"] == {"size": 512, "repeat": 2, "format": "png", "dpi": 300}
    assert sorted(info["files"]) == sorted(pack.files)
    desc = pack.files["description.md"].decode("utf-8")
    assert "3 colorways" in desc and "Mint & Green" in desc and "要確認" in desc


def test_paper_tiles_horizontally():
    """デジタルペーパーは、タイルを横に repeat 回並べた物（つなぎ目なし）。"""
    r = make_pattern(PatternSettings("seigaiha", **SMALL))
    paper = paper_image(r.vector, r.colors, 512, 4)
    assert paper.shape == (512, 512, 3)
    assert np.array_equal(paper[:, :128], paper[:, 128:256]) and np.array_equal(paper[:, :128], paper[:, 384:])
    assert np.array_equal(paper[:128], paper[128:256])            # 青海波のタイルは正方形なので縦にも同じ


def test_preview_sheet_size_and_cells():
    cws = select_colorways("ai,sumi,shu,matsuba,kin,kon,enji")
    pack = make_colorway_pack(_settings(), cws, paper=None)
    img = np.asarray(Image.open(io.BytesIO(pack.files["preview.png"])).convert("RGB"))
    assert img.shape == (2 * 208 + 3 * 10, 6 * 180 + 7 * 10, 3)       # 6 列 × 2 行
    assert not any(k.startswith("paper/") for k in pack.files)
    # 1 マス目の左上は市松の地か柄の色、8 マス目（無い所）は白
    assert tuple(img[12, 12]) in {(31, 58, 95), (244, 239, 228)}
    assert tuple(img[-30, -30]) == (255, 255, 255)


def test_low_contrast_warns_and_errors():
    cws = parse_colorway_text("#808080,#8a8a8a,灰と灰")
    pack = make_colorway_pack(_settings(), cws, paper=None)
    assert any("見えにくい" in w and "灰と灰" in w for w in pack.warnings)
    with pytest.raises(PatternError, match="同じ色"):
        make_colorway_pack(_settings(), parse_colorway_text("#808080,#808080"), paper=None)
    with pytest.raises(PatternError, match="2 回"):
        make_colorway_pack(_settings(), select_colorways("ai") * 2, paper=None)
    with pytest.raises(PatternError, match="まで"):
        make_colorway_pack(_settings(), [Colorway(f"k{i}", (0, 0, 0), (255, 255, 255)) for i in range(MAX_COLORWAYS + 1)])
    for kw in (dict(paper=100), dict(paper=512, paper_repeat=0), dict(paper=512, paper_format="gif")):
        with pytest.raises(PatternError):
            make_colorway_pack(_settings(), select_colorways("ai"), **kw)


def test_pack_is_deterministic_and_zip():
    a = make_colorway_pack(_settings(), select_colorways("ai,sumi"), paper=256)
    b = make_colorway_pack(_settings(), select_colorways("ai,sumi"), paper=256)
    assert a.files == b.files
    z1, z2 = zip_pack(a.files, "市松"), zip_pack(b.files, "市松")
    assert z1 == z2
    with zipfile.ZipFile(io.BytesIO(z1)) as z:
        assert sorted(z.namelist()) == sorted(f"市松/{k}" for k in a.files)
        assert z.read("市松/svg/01_ai.svg") == a.files["svg/01_ai.svg"]


def test_jpg_paper():
    pack = make_colorway_pack(_settings(), select_colorways("kin"), paper=300, paper_repeat=3, paper_format="jpg")
    img = Image.open(io.BytesIO(pack.files["paper/01_kin.jpg"]))
    assert img.format == "JPEG" and img.size == (300, 300)


# ---- CLI ----

def test_cli_colorways(tmp_path, capsys):
    cfile = tmp_path / "配色.txt"
    cfile.write_text("#203040,#e0d0a0,夜と砂\n", encoding="utf-8")
    out = tmp_path / "七宝"
    assert cli_main(["shippo", "--colorways", "ai,sumi", "--colorways-file", str(cfile), "--swap", "--out", str(out),
                     "--png-width", "64", "--pixel-sizes", "16", "--paper", "256", "--zip"]) == 0
    info = json.loads((out / "colorways.json").read_text(encoding="utf-8"))
    assert [e["key"] for e in info["colorways"]] == ["ai", "ai_r", "sumi", "sumi_r", "c01", "c01_r"]
    for e in info["colorways"]:
        for f in e["files"].values():
            assert (out / f).exists()
    assert (out / "preview.png").exists() and (out / "description.md").exists()
    with zipfile.ZipFile(tmp_path / "七宝.zip") as z:
        assert "七宝/paper/05_c01.png" in z.namelist()
    assert "6 通り" in capsys.readouterr().out


def test_cli_colorways_all_motifs(tmp_path):
    assert cli_main(["all", "--colorways", "kin", "--out", str(tmp_path), "--png-width", "32", "--pixel-sizes", "32",
                     "--paper", "0"]) == 0
    assert (tmp_path / "seigaiha" / "svg" / "01_kin.svg").exists()
    assert (tmp_path / "celtic" / "colorways.json").exists()


@pytest.mark.parametrize("argv", [
    ["ichimatsu", "--colorways", "ai", "--preset", "shu"],
    ["ichimatsu", "--colorways", "ai", "--colors", "#000000,#ffffff"],
    ["ichimatsu", "--colorways", "nothing"],
    ["ichimatsu", "--swap"],
    ["ichimatsu", "--colorways", "ai", "--paper", "50"],
    ["ichimatsu", "--colorways-file", "no_such_file.txt"],
])
def test_cli_colorways_errors(tmp_path, argv):
    assert cli_main(argv + ["--out", str(tmp_path / "x")]) == 2


# ---- 32 ビット（Pyodide。ブラウザ版を作るとき用） ----

@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_runs_with_int32_numpy():
    args = (_settings("seigaiha"), select_colorways("ai,mint"))
    expected = make_colorway_pack(*args, paper=256).files
    with emulate_int32():
        got = make_colorway_pack(*args, paper=256).files
    assert got == expected
