"""Pattern App のクロスステッチの図案の PDF（`retrocore/pattern/pdf.py`、CLI の `--stitch … --pdf`）のテスト。

PDF の形（オブジェクトの位置の表・ページの数・圧縮しない・日時を入れない）・記号の数が色ごとの目の数と同じ・
ページの分け方が全部の目を 1 回ずつ覆う・紙の大きさ・同じ設定なら同じバイト・CLI と画面の一致・PDF を作らないときは前と同じ、を確かめる。
テストの入力はコードで作る。
"""

import base64
import json
import re

import numpy as np
import pytest

from apps.pattern.cli import main as cli_main
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.pattern import PatternError, PatternSettings, make_pattern, web
from retrocore.pattern.pdf import (PAPERS, SYMBOLS, Page, ascii_text, build_pdf, chart_layout, difficulty, stitch_pdf,
                                   text_width, wrap)
from retrocore.pattern.stitch import StitchSettings, stitch_from_values

SMALL = {"png_width": 64, "pixel_sizes": (16, 32)}


def _make(motif="seigaiha", **kw):
    st = StitchSettings(**{"width": 64, "height": 64, "pdf": True, **kw})
    return make_pattern(PatternSettings(motif=motif, stitch=st, **SMALL), "x")


def _objects(pdf: bytes) -> dict[int, bytes]:
    return {int(m.group(1)): m.group(2) for m in re.finditer(rb"(\d+) 0 obj\n(.*?)\nendobj\n", pdf, re.S)}


def _symbol_counts(pdf: bytes) -> dict[str, int]:
    counts = {}
    for m in re.finditer(rb" Tm \((.)\) Tj", pdf):
        ch = m.group(1).decode()
        counts[ch] = counts.get(ch, 0) + 1
    return counts


# ---- PDF の形 ----

def test_pdf_structure_and_xref():
    res = _make(floss=("3750", "3865"))
    pdf = res.files["_stitch.pdf"]
    assert pdf.startswith(b"%PDF-1.4\n") and pdf.endswith(b"%%EOF\n")
    # オブジェクトの位置の表が、それぞれの「N 0 obj」を指している
    start = int(re.search(rb"startxref\n(\d+)\n", pdf).group(1))
    assert pdf[start:start + 4] == b"xref"
    entries = re.findall(rb"(\d{10}) 00000 n ", pdf[start:])
    for i, off in enumerate(entries, start=1):
        assert pdf[int(off):].startswith(f"{i} 0 obj\n".encode())
    objs = _objects(pdf)
    assert len(objs) == len(entries)
    # 文字は標準のフォント・圧縮しない・日時なし
    assert b"/BaseFont /Helvetica " in pdf and b"/BaseFont /Helvetica-Bold " in pdf
    assert b"/Filter" not in pdf and b"CreationDate" not in pdf and b"/Image" not in pdf
    # ページの数と、それぞれの中身の長さ
    info = json.loads(res.files["_stitch.json"])
    assert pdf.count(b"/Type /Page ") == info["pdf"]["pages"] == 5
    for body in objs.values():
        m = re.match(rb"<< /Length (\d+) >>\nstream\n", body)
        if m:
            assert len(body) - m.end() - len(b"endstream") == int(m.group(1))
    assert all(b < 128 for b in pdf[15:])   # 2 行目のバイナリの印のほかは ASCII


def test_symbols_match_stitch_counts():
    """記号の図の記号の数 ＝ 色ごとの目の数（色の表にも 1 つずつ）。"""
    res = _make(motif="asanoha", width=48, height=40, shape="square", border=3, floss=("321", "310", "ecru"),
                stitch_ground=True)
    info = json.loads(res.files["_stitch.json"])
    counts = _symbol_counts(res.files["_stitch.pdf"])
    expect = {SYMBOLS[c["index"] - 1]: c["stitches"] + 1 for c in info["colors"]}
    assert counts == expect
    assert info["pdf"]["symbols"] == {str(c["index"]): SYMBOLS[c["index"] - 1] for c in info["colors"]}


def test_key_names_and_draft_terms():
    pdf = _make(floss=("blanc",)).files["_stitch.pdf"]
    for text in (b"Seigaiha", b"Cross Stitch Pattern", b"BLANC", b"White", b"68 x 68 stitches", b"14-count",
                 b"Terms of use \\(DRAFT\\)", b"The seller must rewrite", b"approximate", b"Symbol chart", b"Color chart"):
        assert text in pdf, text
    # 糸の番号を使わないときは、色の値を名前にする
    pdf2 = _make().files["_stitch.pdf"]
    assert b"Custom color #f4efe4" in pdf2 and b"(No.)" in pdf2


def test_same_settings_same_bytes():
    assert _make(floss=("3750",)).files["_stitch.pdf"] == _make(floss=("3750",)).files["_stitch.pdf"]


def test_letter_paper():
    a4 = _make(pdf_paper="a4").files["_stitch.pdf"]
    letter = _make(pdf_paper="letter").files["_stitch.pdf"]
    assert b"/MediaBox [0 0 595.28 841.89]" in a4
    assert b"/MediaBox [0 0 612 792]" in letter
    with pytest.raises(PatternError, match="紙"):
        _make(pdf_paper="b5")


# ---- 記号の図の分け方 ----

@pytest.mark.parametrize("paper", list(PAPERS))
@pytest.mark.parametrize("tw, th", [(68, 68), (20, 90), (156, 106), (404, 404)])
def test_chart_layout_covers_every_stitch_once(paper, tw, th):
    cell, parts = chart_layout(tw, th, *PAPERS[paper])
    seen = np.zeros((th, tw), dtype=np.int32)
    for c0, r0, cols, rows in parts:
        seen[r0:r0 + rows, c0:c0 + cols] += 1
        if len(parts) > 1:   # 分けるときは 10 目の区切りで
            assert c0 % 10 == 0 and r0 % 10 == 0
    assert (seen == 1).all()
    assert cell >= 7.0
    if tw <= 68 and th <= 68:
        assert len(parts) == 1


def test_large_design_splits_pages():
    res = _make(motif="asanoha", width=150, height=100, shape="square", border=3)
    info = json.loads(res.files["_stitch.json"])
    assert info["pdf"]["chart_pages"] > 1
    assert info["pdf"]["pages"] == 4 + info["pdf"]["chart_pages"]
    assert b"Symbol chart - part 1 of" in res.files["_stitch.pdf"]
    total = sum(c["stitches"] for c in info["colors"])
    assert sum(_symbol_counts(res.files["_stitch.pdf"]).values()) == total + len(info["colors"])


# ---- 文字 ----

def test_ascii_text_and_widths():
    assert ascii_text("Seigaihō — “waves” × 青") == 'Seigaiho - "waves" x '
    assert text_width("X", 10, bold=True) == pytest.approx(6.67)
    assert text_width("ii", 10) == pytest.approx(4.44)
    lines = wrap("one two three four five six seven", 10, 60)
    assert len(lines) > 1 and all(text_width(l, 10) <= 60 for l in lines)


def test_build_pdf_escapes_text():
    p = Page(100, 100)
    p.text(10, 20, "a (b) \\ c")
    pdf = build_pdf([p], "t")
    assert b"(a \\(b\\) \\\\ c) Tj" in pdf


def test_difficulty():
    assert difficulty(2, 0, 1000) == "Beginner"
    assert difficulty(3, 1, 1000) == "Intermediate"
    assert difficulty(12, 0, 1000) == "Advanced"


# ---- 作らないときは前と同じ・CLI と画面 ----

def test_without_pdf_no_pdf_file_and_same_json():
    with_pdf = _make(floss=("3750",))
    without = make_pattern(PatternSettings(motif="seigaiha", stitch=StitchSettings(width=64, height=64, floss=("3750",)),
                                           **SMALL), "x")
    assert "_stitch.pdf" not in without.files
    a = json.loads(with_pdf.files["_stitch.json"])
    b = json.loads(without.files["_stitch.json"])
    assert "pdf" not in b and "x_stitch.pdf" not in b["files"]
    a.pop("pdf")
    a["files"].remove("x_stitch.pdf")
    assert a == b
    for k in ("_stitch.png", "_stitch_preview.png"):
        assert with_pdf.files[k] == without.files[k]


def test_cli_and_web_match(tmp_path):
    cli_main(["seigaiha", "--out", str(tmp_path / "s"), "--png-width", "64", "--pixel-sizes", "16,32",
              "--stitch", "64", "--border", "2", "--floss", "blanc", "--pdf", "--pdf-paper", "letter"])
    res = json.loads(web.pattern_for_web(json.dumps({
        "motif": "seigaiha", "out": "s", "png_width": 64, "pixel_sizes": "16,32", "color_mode": "preset", "preset": "ai",
        "stitch": {"size": "64", "border": "2", "floss": "blanc", "pdf": True, "pdf_paper": "letter"}})))
    assert res["ok"], res
    files = {f["name"]: base64.b64decode(f["data"]) for f in res["files"]}
    assert "s_stitch.pdf" in files
    assert sorted(files) == sorted(p.name for p in tmp_path.iterdir())
    for name, data in files.items():
        assert (tmp_path / name).read_bytes() == data, name
    assert res["info"]["stitch"]["pdf"] == {"pages": 5, "paper": "letter"}


def test_cli_errors(capsys):
    assert cli_main(["seigaiha", "--pdf"]) == 2
    assert "--stitch" in capsys.readouterr().err
    assert cli_main(["seigaiha", "--stitch", "64", "--pdf-paper", "letter"]) == 2
    assert "--pdf" in capsys.readouterr().err
    with pytest.raises(PatternError):
        stitch_from_values("64", pdf_paper="letter")


def test_web_spec_has_pdf_papers():
    s = web.spec()["stitch"]
    assert s["pdf_papers"] == list(PAPERS) and s["default_pdf_paper"] == "a4"


def test_stitch_pdf_direct_small():
    index = np.zeros((12, 12), dtype=np.uint8)
    index[2:10, 3] = 1
    info = {"motif": "seigaiha", "colors": [{"index": 1, "hex": "#ff0000", "roles": ["figure"], "stitches": 8}],
            "sizes": [{"count": c, "inch": [1.0, 1.0], "cm": [2.5, 2.5]} for c in (14, 16, 18)], "stitches": 8,
            "isolated": {"count": 0}, "fabric": "#ffffff", "stitch": {"ground": "skipped"}, "brand": None}
    pdf, rec = stitch_pdf(index, [(255, 255, 255), (255, 0, 0)], info, {"name_en": "Test"})
    assert rec["pages"] == 5 and rec["chart_pages"] == 1
    assert _symbol_counts(pdf) == {"X": 9}


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_int32():
    with emulate_int32():
        _make(floss=("blanc", "3820"))
        _make(motif="asanoha", width=150, height=100, shape="square", stitch_ground=True)


# ---- 利用の決まり（本番の英文） ----

def test_final_terms_with_shop():
    pdf = _make(floss=("blanc",), pdf_shop="WaveStitchShop").files["_stitch.pdf"]
    assert b"Terms of use \\(DRAFT\\)" not in pdf and b"The seller must rewrite" not in pdf
    assert b"[the seller" not in pdf and b"[year]" not in pdf
    for text in (b"Terms of use", b"in small quantities", b"Pattern by WaveStitchShop",
                 b"Copyright \\(c\\) WaveStitchShop", b"message WaveStitchShop through the shop"):
        assert text in pdf, text
    info = json.loads(_make(floss=("blanc",), pdf_shop="WaveStitchShop").files["_stitch.json"])
    assert info["pdf"]["terms"] == "final"
    assert json.loads(_make(floss=("blanc",)).files["_stitch.json"])["pdf"]["terms"] == "draft"
    # 同じ設定なら同じバイト列（年を入れないので日付で変わらない）
    assert pdf == _make(floss=("blanc",), pdf_shop="WaveStitchShop").files["_stitch.pdf"]


def test_final_terms_personal_and_contact():
    pdf = _make(pdf_shop="Shop", pdf_finished="personal", pdf_contact="message me on Etsy").files["_stitch.pdf"]
    assert b"personal use and gifts only" in pdf and b"in small quantities" not in pdf
    assert b"Questions: message me on Etsy" in pdf


def test_terms_errors(capsys):
    for kw in ({"pdf_shop": "Shop", "stitch": "64"}, {"stitch": "64", "pdf": True, "pdf_contact": "x"},
               {"stitch": "64", "pdf": True, "pdf_finished": "personal"},
               {"stitch": "64", "pdf": True, "pdf_shop": "和風"}, {"stitch": "64", "pdf": True, "pdf_shop": "x" * 41},
               {"stitch": "64", "pdf": True, "pdf_shop": "Shop", "pdf_finished": "nope"}):
        with pytest.raises(PatternError):
            stitch_from_values(**kw)
    assert cli_main(["seigaiha", "--stitch", "64", "--pdf-shop", "Shop"]) == 2
    assert "--pdf-shop" in capsys.readouterr().err
    st = stitch_from_values("64", pdf=True, pdf_shop="Shop", pdf_contact="hi")
    assert st.seller() == {"shop": "Shop", "finished": "sell-small", "contact": "hi"}
