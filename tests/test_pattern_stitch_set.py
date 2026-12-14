"""Pattern App の配色の組の図案（`retrocore/pattern/stitch_set.py`、CLI の `--stitch … --stitch-set`）のテスト。

組の表の中身（糸の番号が表にある・柄と縁が違う）・PDF の形とページ・記号の数が目の数と同じ・表紙の大きさと見本の四角が
`stitched.py` の 1 目の絵と同じ・同じ設定なら同じバイト・CLI と画面の一致・組を使わないときは前と同じ・エラー、を確かめる。
テストの入力はコードで作る。
"""

import base64
import io
import json
import re

import numpy as np
import pytest
from PIL import Image

from apps.pattern.cli import main as cli_main
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.pattern import PatternError, PatternSettings, make_pattern, web
from retrocore.pattern import stitch_set as ss
from retrocore.pattern.stitch import StitchSettings, load_floss, stitch_from_values
from retrocore.pattern.stitched import render_cells

SMALL = {"png_width": 64, "pixel_sizes": (16, 32)}


def _make(motif="seigaiha", **kw):
    st = StitchSettings(**{"width": 64, "height": 64, "stitch_set": "wa12", **kw})
    return make_pattern(PatternSettings(motif=motif, stitch=st, **SMALL), "x")


@pytest.fixture(scope="module")
def made():
    return _make()


def test_sets_table():
    data = ss.load_sets()
    floss = load_floss()
    for name in ss.set_names():
        cws = ss.colorways(name)
        assert 1 <= len(cws) <= ss.COLS * ss.ROWS
        for cw in cws:
            assert cw["figure"]["floss"] in floss and cw["border"]["floss"] in floss
            assert cw["figure"]["floss"] != cw["border"]["floss"]
            assert cw["fabric"]["key"] in data["fabrics"]
    assert len(ss.colorways("wa12")) == 12
    # 表紙の漢字は、組を作った文様の分だけある
    for m in data["motifs"]:
        from retrocore.pattern import catalog
        assert ss.has_glyphs("kanji", catalog.load_catalog()[m]["name"])
    assert all(ss.has_glyphs(k, "".join(chr(i) for i in range(32, 127))) for k in ("text", "small"))


def test_files_and_record(made):
    files, info = made.files, json.loads(made.files["_stitch.json"])
    assert {"_set.pdf", "_set_cover.png"} <= set(files)
    assert "x_set.pdf" in info["files"] and "x_set_cover.png" in info["files"]
    rec = info["set"]
    assert rec["name"] == "wa12" and rec["count"] == 12 and rec["pdf"]["pages"] == 20
    # ふつうの出力は 1 番の配色
    first = ss.colorways("wa12")[0]
    assert info["fabric"] == first["fabric"]["hex"]
    assert [c["floss"] for c in info["colors"]] == [first["figure"]["floss"], first["border"]["floss"]]
    assert made.info["stitch"]["set"] == {"name": "wa12", "count": 12, "pages": 20, "paper": "a4", "cover": [2000, 2000]}


def test_pdf_structure_and_symbols(made):
    pdf = made.files["_set.pdf"]
    assert pdf.startswith(b"%PDF-1.4\n") and pdf.endswith(b"%%EOF\n") and b"CreationDate" not in pdf
    start = int(re.search(rb"startxref\n(\d+)\n", pdf).group(1))
    entries = re.findall(rb"(\d{10}) 00000 n ", pdf[start:])
    for i, off in enumerate(entries, start=1):
        assert pdf[int(off):].startswith(f"{i} 0 obj\n".encode())
    assert pdf.count(b"/Type /Page ") == 20
    # 表紙の絵が 1 枚（1000 × 1000 画素）
    assert pdf.count(b"/Subtype /Image") == 1 and b"/Width 1000 /Height 1000" in pdf
    # 記号の数 ＝ 目の数（配色の表の記号の分を足す）
    info = json.loads(made.files["_stitch.json"])
    n = {c["roles"][0]: c["stitches"] for c in info["colors"]}
    counts = {}
    for m in re.finditer(rb" Tm \((.)\) Tj", pdf):
        counts[m.group(1)] = counts.get(m.group(1), 0) + 1
    assert counts[b"X"] == n["figure"] + 12 and counts[b"O"] == n["border"] + 12
    for t in (b"About Seigaiha", b"is said to", b"No generative AI", b"DRAFT", b"DMC 3731", b"skein",
              b"What you need", b"tapestry needle", b"Color chart 01", b"Color chart 12", b"Questions:"):
        assert t in pdf


def test_skeins():
    from retrocore.pattern.pdf import skeins
    assert [skeins(n) for n in (0, 1, 1272, 1273, 2545, 2546)] == [0, 1, 1, 2, 2, 3]


def test_cover(made):
    img = np.asarray(Image.open(io.BytesIO(made.files["_set_cover.png"])))
    assert img.shape == (2000, 2000, 3)
    # 見本の四角は stitched.py の 1 目の絵と同じ（配色ごとに）
    from retrocore.pattern.stitch import choose_tile
    _, tile, _ = choose_tile("seigaiha", StitchSettings(64, 64), 1, None)
    cell_idx = ss.cover_index(tile, 2)
    assert set(np.unique(cell_idx).tolist()) == {0, 1, 2}
    margin = (ss.COVER_SIZE - (ss.COLS * ss.CELL_PX + (ss.COLS - 1) * ss.GAP_X)) // 2
    for i, cw in enumerate(ss.colorways("wa12")):
        r, c = divmod(i, ss.COLS)
        x0, y0 = margin + c * (ss.CELL_PX + ss.GAP_X), ss.GRID_TOP + r * ss.ROW_H
        want = render_cells(cell_idx, ss.palette_of(cw), ss.CELL_STITCH_PX)
        assert np.array_equal(img[y0:y0 + ss.CELL_PX, x0:x0 + ss.CELL_PX], want), cw["no"]
    # 題名の所に文字（墨色に近い画素）がある
    assert (img[100:300, 600:1400].sum(axis=2) < 300).sum() > 5000


def test_same_bytes_and_plain_unchanged(made):
    again = _make()
    for k in ("_set.pdf", "_set_cover.png", "_stitch.json"):
        assert again.files[k] == made.files[k]
    # 組を使わないときは、1 番の配色を糸と布で書いたときと同じ（組のファイルと記録だけが増える）
    first = ss.colorways("wa12")[0]
    plain = make_pattern(PatternSettings(motif="seigaiha", stitch=StitchSettings(
        64, 64, floss=(first["figure"]["floss"], first["border"]["floss"]), fabric=first["fabric"]["hex"]), **SMALL), "x")
    for k in ("_stitch.png", "_stitch_preview.png"):
        assert plain.files[k] == made.files[k]
    assert "_set.pdf" not in plain.files and "set" not in json.loads(plain.files["_stitch.json"])


def test_missing_kanji_warns():
    res = _make(motif="asanoha", width=64, height=64)
    assert any("漢字" in w for w in res.warnings)
    assert "_set_cover.png" in res.files


def test_cli_and_web_match(tmp_path):
    cli_main(["seigaiha", "--out", str(tmp_path / "s"), "--png-width", "64", "--pixel-sizes", "16,32",
              "--stitch", "48", "--border", "2", "--stitch-set", "wa12", "--pdf-paper", "letter"])
    res = json.loads(web.pattern_for_web(json.dumps({
        "motif": "seigaiha", "out": "s", "png_width": 64, "pixel_sizes": "16,32", "color_mode": "preset", "preset": "ai",
        "stitch": {"size": "48", "border": "2", "set": "wa12", "pdf_paper": "letter"}})))
    assert res["ok"], res
    files = {f["name"]: base64.b64decode(f["data"]) for f in res["files"]}
    assert {"s_set.pdf", "s_set_cover.png"} <= set(files)
    assert sorted(files) == sorted(p.name for p in tmp_path.iterdir())
    for name, data in files.items():
        assert (tmp_path / name).read_bytes() == data, name
    assert web.spec()["stitch"]["sets"][0]["key"] == "wa12"


def test_errors(capsys):
    assert cli_main(["seigaiha", "--stitch-set", "wa12"]) == 2
    assert "--stitch" in capsys.readouterr().err
    assert cli_main(["seigaiha", "--stitch", "64", "--stitch-set", "wa12", "--floss", "blanc"]) == 2
    assert "--floss" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli_main(["seigaiha", "--stitch", "64", "--stitch-set", "nope"])
    with pytest.raises(PatternError):
        stitch_from_values("64", stitch_set="nope")
    with pytest.raises(PatternError):
        stitch_from_values("64", stitch_set="wa12", fabric="#000000")
    with pytest.raises(PatternError):
        stitch_from_values("64", stitch_set="wa12", stitch_ground=True)
    assert stitch_from_values("64", stitch_set="wa12", pdf_paper="letter").pdf_paper == "letter"


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_int32():
    with emulate_int32():
        _make(width=40, height=40)


def test_set_final_terms():
    files = _make(pdf_shop="WaveStitchShop").files
    pdf = files["_set.pdf"]
    assert b"Terms of use \\(DRAFT\\)" not in pdf and b"Pattern by WaveStitchShop" in pdf
    assert b"[shop name" not in pdf
    assert json.loads(files["_stitch.json"])["set"]["pdf"]["terms"] == "final"
