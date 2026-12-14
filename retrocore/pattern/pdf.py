"""クロスステッチの図案の PDF（`--stitch` の `--pdf`）。

PDF は画像を貼らずに、文字と線で直接書く（Pattern Keeper などの図案のアプリが、記号と格子を読めるように）。
NumPy と Pillow だけで動かすため、PDF の書き出しをここに小さく書く。文字は PDF の標準のフォント（Helvetica・Helvetica-Bold。
ファイルに埋め込まない）で、日本語の文字は書けないので PDF の中は英語にする。

ページ:

1. 表紙: 題名・完成図（色の四角で描く）・目の数・色の数・刺す目の数・難しさ・14 カウントの大きさ
2. 色の表と大きさ: 記号・色の見本・DMC の番号と名前・目の数・使う所、14・16・18 カウントの仕上がりと布を切る大きさ、刺し方、文様の意味
3. 色付きの図（1 ページに全体。タブレットで見る用）
4. 記号の図（白黒。10 目ごとの太線・中心の矢印・10 目ごとの番号。1 ページに入らなければ 10 目の区切りでページを分ける）
5. 利用の決まり（**仮の英文**。売る前に利用者が書き直す、とページに書く）

日時を入れず、圧縮もしない（ZIP の書き出しと同じく、どこで作っても同じバイトになるように）。
"""

from __future__ import annotations

import unicodedata
import zlib

import numpy as np

from .convert import PatternError, parse_color

PAPERS = {"a4": (595.28, 841.89), "letter": (612.0, 792.0)}   # ポイント（1/72 インチ）
DEFAULT_PAPER = "a4"
MARGIN = 36.0
SYMBOLS = ("X", "O", "#", "+", "S", "V", "Z", "*", "=", "N", "T", "H")   # 色ごとの記号（色の番号の順）
CHART_MIN_CELL = 7.0       # 記号の図を 1 ページに収めるときの 1 目の最小（ポイント。約 2.5 mm）
CHART_MAX_CELL = 12.0      # 1 目の最大
CHART_SPLIT_CELL = 8.0     # ページを分けるときの 1 目
FABRIC_MARGIN_IN = 3       # 布を切るときの周りの余白（インチ）
ROLE_EN = {"figure": "Pattern", "border": "Border", "ground": "Background"}

# Helvetica・Helvetica-Bold の文字の幅（文字コード 32〜126、1000 分の 1 em）。
# Adobe の Core 14 AFM（Helvetica.afm・Helvetica-Bold.afm, Copyright (c) 1985, 1987, 1989, 1990, 1997 Adobe Systems
# Incorporated. All Rights Reserved.）の幅の値だけを写した。文字を中央にそろえるのに使う。
_WIDTHS = {
    False: [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556,
            556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667,
            556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556, 333, 556,
            556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722,
            500, 500, 500, 334, 260, 334, 584],
    True: [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556, 556,
           556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278, 556, 722,
           611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584, 556, 333, 556,
           611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778,
           556, 556, 500, 389, 280, 389, 584],
}
CAP_HEIGHT = 0.718          # Helvetica の大文字の高さ（em）

_REPLACE = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "×": "x",
            "…": "...", " ": " "}


def ascii_text(s: str) -> str:
    """PDF の標準のフォントで書ける文字（ASCII）にする（ō → o。書けない文字は落とす）。"""
    s = "".join(_REPLACE.get(ch, ch) for ch in str(s))
    s = unicodedata.normalize("NFKD", s)
    return "".join(ch for ch in s if 32 <= ord(ch) < 127)


def text_width(s: str, size: float, bold: bool = False) -> float:
    w = _WIDTHS[bold]
    return sum(w[ord(ch) - 32] for ch in s) * size / 1000.0


def wrap(s: str, size: float, width: float, bold: bool = False) -> list[str]:
    words, lines, cur = ascii_text(s).split(), [], ""
    for word in words:
        cand = f"{cur} {word}" if cur else word
        if cur and text_width(cand, size, bold) > width:
            lines.append(cur)
            cur = word
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _n(v: float) -> str:
    """PDF に書く数（小数 2 桁まで。どこで作っても同じ文字になるように丸めてから書く）。"""
    v = round(float(v), 2)
    if v == int(v):
        return str(int(v))
    return f"{v:.2f}".rstrip("0")


def _c(v: int) -> str:
    return f"{v / 255:.3f}".rstrip("0").rstrip(".") if v else "0"


def _esc(s: str) -> str:
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class Page:
    """1 ページ。座標は左上を原点に、下へ y が増える（書くときに PDF の向きに直す）。"""

    def __init__(self, w: float, h: float):
        self.w, self.h = w, h
        self.ops: list[str] = []
        self.images: list[np.ndarray] = []   # 貼る絵（RGB の uint8。配色の組の表紙だけで使う）

    def image(self, x, y, w, h, rgb: np.ndarray):
        """絵を貼る（左上 (x, y)、幅 w・高さ h のポイント）。"""
        self.ops.append(f"q {_n(w)} 0 0 {_n(h)} {_n(x)} {_n(self.h - y - h)} cm /Im{len(self.images)} Do Q")
        self.images.append(rgb)

    def fill(self, rgb):
        self.ops.append(f"{_c(rgb[0])} {_c(rgb[1])} {_c(rgb[2])} rg")

    def stroke(self, rgb, width: float):
        self.ops.append(f"{_c(rgb[0])} {_c(rgb[1])} {_c(rgb[2])} RG {_n(width)} w")

    def rect(self, x, y, w, h, op="f"):
        self.ops.append(f"{_n(x)} {_n(self.h - y - h)} {_n(w)} {_n(h)} re {op}")

    def lines(self, segs, rgb, width: float):
        """線をまとめて引く（segs は (x0, y0, x1, y1) の並び）。"""
        if not segs:
            return
        self.stroke(rgb, width)
        for x0, y0, x1, y1 in segs:
            self.ops.append(f"{_n(x0)} {_n(self.h - y0)} m {_n(x1)} {_n(self.h - y1)} l")
        self.ops.append("S")

    def triangle(self, pts, rgb):
        self.fill(rgb)
        (x0, y0), (x1, y1), (x2, y2) = pts
        self.ops.append(f"{_n(x0)} {_n(self.h - y0)} m {_n(x1)} {_n(self.h - y1)} l {_n(x2)} {_n(self.h - y2)} l f")

    def text(self, x, y, s, size=10.0, bold=False, align="left", rgb=(0, 0, 0)):
        """y は文字の下の線（ベースライン）。"""
        s = ascii_text(s)
        if align != "left":
            w = text_width(s, size, bold)
            x -= w if align == "right" else w / 2
        self.fill(rgb)
        self.ops.append(f"BT /{'F2' if bold else 'F1'} {_n(size)} Tf {_n(x)} {_n(self.h - y)} Td ({_esc(s)}) Tj ET")

    def symbols(self, items, size: float, bold=True):
        """記号をまとめて書く（items は (中心 x, ベースライン y, 文字)）。"""
        if not items:
            return
        self.fill((0, 0, 0))
        self.ops.append(f"BT /{'F2' if bold else 'F1'} {_n(size)} Tf")
        for cx, y, ch in items:
            x = cx - text_width(ch, size, bold) / 2
            self.ops.append(f"1 0 0 1 {_n(x)} {_n(self.h - y)} Tm ({_esc(ch)}) Tj")
        self.ops.append("ET")

    def content(self) -> bytes:
        return ("\n".join(self.ops) + "\n").encode("latin-1")


def build_pdf(pages: list[Page], title: str) -> bytes:
    """ページの並び → PDF のバイト列（日時・ID を入れない）。絵はページの後ろに zlib で縮めて入れる（絵の無い PDF は圧縮しない）。"""
    n = len(pages)
    objs: list[bytes] = []
    kids = " ".join(f"{6 + 2 * i} 0 R" for i in range(n))
    objs.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objs.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    for base in ("Helvetica", "Helvetica-Bold"):
        objs.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /{base} /Encoding /WinAnsiEncoding >>".encode())
    objs.append(f"<< /Title ({_esc(ascii_text(title))}) /Producer (Pattern App) >>".encode("latin-1"))
    images: list[np.ndarray] = []
    for i, p in enumerate(pages):
        content = p.content()
        xobj = ""
        if p.images:
            refs = " ".join(f"/Im{j} {6 + 2 * n + len(images) + j} 0 R" for j in range(len(p.images)))
            xobj = f" /XObject << {refs} >>"
            images += p.images
        objs.append((f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {_n(p.w)} {_n(p.h)}] "
                     f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >>{xobj} >> /Contents {7 + 2 * i} 0 R >>").encode())
        objs.append(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"endstream")
    for img in images:
        h, w = img.shape[:2]
        data = zlib.compress(np.ascontiguousarray(img, dtype=np.uint8).tobytes(), 6)
        objs.append(f"<< /Type /XObject /Subtype /Image /Width {w} /Height {h} /ColorSpace /DeviceRGB "
                    f"/BitsPerComponent 8 /Filter /FlateDecode /Length {len(data)} >>\nstream\n".encode()
                    + data + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


# ---- 図 ----

def _lum(rgb) -> float:
    return 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]


def _label_step(cell: float) -> int:
    for step in (10, 20, 50, 100):
        if step * cell >= 14:
            return step
    return 200


def draw_cells(page: Page, index: np.ndarray, palette, x0, y0, cell, c0=0, r0=0, cols=None, rows=None):
    """色の四角で描く（番号 0 は布の色 ＝ palette[0]）。同じ色が横に続く所は 1 つの四角にまとめる。"""
    h, w = index.shape
    cols = w - c0 if cols is None else cols
    rows = h - r0 if rows is None else rows
    sub = index[r0:r0 + rows, c0:c0 + cols]
    page.fill(palette[0])
    page.rect(x0, y0, cols * cell, rows * cell)
    for k in range(1, len(palette)):
        runs = []
        for r in range(rows):
            line = sub[r] == k
            if not line.any():
                continue
            edges = np.flatnonzero(np.diff(np.concatenate(([False], line, [False])).astype(np.int8)))
            for a, b in zip(edges[0::2].tolist(), edges[1::2].tolist()):
                runs.append((a, r, b - a))
        if runs:
            page.fill(palette[k])
            for a, r, n in runs:
                page.rect(x0 + a * cell, y0 + r * cell, n * cell, cell)


def draw_chart(page: Page, index: np.ndarray, x0, y0, cell, c0, r0, cols, rows, *, mode, palette, symbols):
    """図の 1 枚（mode は "color" か "symbol"）。格子（10 目ごとに太線）・10 目ごとの番号（上と左）・中心の矢印（4 辺）。
    番号と中心は全体の図の上の位置で数える（ページを分けても同じ番号）。"""
    th, tw = index.shape
    gw, gh = cols * cell, rows * cell
    if mode == "color":
        draw_cells(page, index, palette, x0, y0, cell, c0, r0, cols, rows)
        dark = _lum(palette[0]) < 128
        thin_rgb, bold_rgb = ((150, 150, 150), (235, 235, 235)) if dark else ((150, 150, 150), (0, 0, 0))
    else:
        items = []
        sub = index[r0:r0 + rows, c0:c0 + cols]
        base = cell / 2 + cell * 0.36 * CAP_HEIGHT
        ys, xs = np.nonzero(sub)
        for r, c, k in zip(ys.tolist(), xs.tolist(), sub[ys, xs].tolist()):
            items.append((x0 + (c + 0.5) * cell, y0 + r * cell + base, symbols[k - 1]))
        page.symbols(items, cell * 0.72)
        thin_rgb, bold_rgb = (140, 140, 140), (0, 0, 0)
    thin, bold = [], []
    for i in range(cols + 1):
        g = c0 + i
        x = x0 + i * cell
        (bold if g % 10 == 0 or i in (0, cols) else thin).append((x, y0, x, y0 + gh))
    for j in range(rows + 1):
        g = r0 + j
        y = y0 + j * cell
        (bold if g % 10 == 0 or j in (0, rows) else thin).append((x0, y, x0 + gw, y))
    if cell >= 3:
        page.lines(thin, thin_rgb, 0.25)
    page.lines(bold, bold_rgb, 0.8)
    # 番号（全体の何目目か）
    step = _label_step(cell)
    for g in range((c0 // step + 1) * step, c0 + cols + 1, step):
        page.text(x0 + (g - c0) * cell, y0 - 3, str(g), size=6, align="center")
    for g in range((r0 // step + 1) * step, r0 + rows + 1, step):
        page.text(x0 - 3, y0 + (g - r0) * cell + 2, str(g), size=6, align="right")
    # 中心の矢印
    arrow = (200, 40, 40)
    cx, cy = tw / 2, th / 2
    if c0 <= cx <= c0 + cols:
        x = x0 + (cx - c0) * cell
        page.triangle([(x - 4, y0 - 16), (x + 4, y0 - 16), (x, y0 - 10)], arrow)
        page.triangle([(x - 4, y0 + gh + 9), (x + 4, y0 + gh + 9), (x, y0 + gh + 3)], arrow)
    if r0 <= cy <= r0 + rows:
        y = y0 + (cy - r0) * cell
        page.triangle([(x0 - 22, y - 4), (x0 - 22, y + 4), (x0 - 16, y)], arrow)
        page.triangle([(x0 + gw + 9, y - 4), (x0 + gw + 9, y + 4), (x0 + gw + 3, y)], arrow)


def chart_layout(tw: int, th: int, pw: float, ph: float):
    """記号の図の 1 目の大きさと、ページの分け方 [(c0, r0, cols, rows)]。"""
    aw, ah = chart_area(pw, ph)[2:]
    fit = min(aw / tw, ah / th)
    if fit >= CHART_MIN_CELL:
        return min(fit, CHART_MAX_CELL), [(0, 0, tw, th)]
    cell = CHART_SPLIT_CELL
    ncol = max(10, int(aw // cell) // 10 * 10)
    nrow = max(10, int(ah // cell) // 10 * 10)
    parts = []
    for r0 in range(0, th, nrow):
        for c0 in range(0, tw, ncol):
            parts.append((c0, r0, min(ncol, tw - c0), min(nrow, th - r0)))
    return cell, parts


def chart_area(pw: float, ph: float):
    """図を描ける所 (x, y, 幅, 高さ)（見出しの下・番号と矢印の分をあける）。"""
    x, y = MARGIN + 26, MARGIN + 40 + 18
    return x, y, pw - x - MARGIN - 12, ph - y - MARGIN - 22


def difficulty(n_colors: int, isolated: int, stitches: int) -> str:
    """難しさの目安（自分で決めた大まかな決まり。色が 3 つまでで孤立した目が無ければ Beginner）。"""
    if n_colors <= 3 and isolated == 0:
        return "Beginner"
    if n_colors <= 8 and isolated <= 0.02 * max(stitches, 1):
        return "Intermediate"
    return "Advanced"


# ---- ページ ----

def _header(page: Page, title: str, sub: str = ""):
    page.text(MARGIN, MARGIN + 16, title, size=16, bold=True)
    if sub:
        page.text(MARGIN, MARGIN + 31, sub, size=9, rgb=(80, 80, 80))


def _footer(page: Page, name: str, i: int, n: int):
    page.text(page.w / 2, page.h - MARGIN + 14, f"{name}  -  page {i} of {n}", size=8, align="center", rgb=(90, 90, 90))


def _fmt_int(v: int) -> str:
    return f"{v:,}"


def _thread_rows(colors: list[dict]):
    rows = []
    for k, c in enumerate(colors):
        dmc = c.get("floss", "-")
        dmc = dmc.upper() if dmc in ("blanc", "ecru") else dmc
        name = c.get("floss_name") or f"Custom color {c['hex']}"
        rows.append({"symbol": SYMBOLS[k], "rgb": parse_color(c["hex"]), "dmc": dmc, "name": name,
                     "stitches": c["stitches"], "use": ", ".join(ROLE_EN.get(r, r) for r in c["roles"])})
    return rows


def _sizes_block(p: Page, y: float, sizes: list[dict], pw: float) -> float:
    """仕上がりの大きさと布を切る大きさの表（y は見出しの位置。表の下の y を返す）。"""
    p.text(MARGIN, y, "Finished size", size=12, bold=True)
    y += 16
    heads = ("Fabric count", "Finished size (in)", "Finished size (cm)",
             f"Fabric to cut, {FABRIC_MARGIN_IN} in margin (in)", "Fabric to cut (cm)")
    sx = [MARGIN, MARGIN + 80, MARGIN + 180, MARGIN + 280, MARGIN + 430]
    for x, head in zip(sx, heads):
        p.text(x, y, head, size=9, bold=True)
    p.lines([(MARGIN, y + 4, pw - MARGIN, y + 4)], (0, 0, 0), 0.6)
    y += 18
    for s in sizes:
        cut_in = [round(v + 2 * FABRIC_MARGIN_IN, 1) for v in s["inch"]]
        cut_cm = [round((v + 2 * FABRIC_MARGIN_IN) * 2.54, 1) for v in s["inch"]]
        vals = (f"{s['count']}-count", f"{s['inch'][0]} x {s['inch'][1]}", f"{s['cm'][0]} x {s['cm'][1]}",
                f"{cut_in[0]} x {cut_in[1]}", f"{cut_cm[0]} x {cut_cm[1]}")
        for x, v in zip(sx, vals):
            p.text(x, y, v, size=10)
        y += 16
    return y


FINISHED_CHOICES = ("sell-small", "personal")   # 刺した完成品: 少量なら売ってよい / 個人で楽しむだけ
FINISHED_TEXT = {
    "sell-small": "Finished pieces: you may sell pieces that you stitched by hand yourself, in small quantities. "
                  "Please credit \"Pattern by {shop}\". Selling kits, charts or patterns made from this design "
                  "is not allowed.",
    "personal": "Finished pieces are for personal use and gifts only. Please do not sell them.",
}


def seller_terms(seller: dict) -> list[str]:
    """売る人の名前（seller = {"shop", "finished", "contact"}）を入れた利用の決まりの行（英語。仮の文ではない）。"""
    shop = seller["shop"]
    contact = seller.get("contact")
    return [
        "This pattern is for personal use. You may print it as many times as you need for your own stitching.",
        "Do not share, copy, resell or redistribute this PDF or the chart, in whole or in part, "
        "in print or digital form.",
        FINISHED_TEXT[seller.get("finished") or FINISHED_CHOICES[0]].format(shop=shop),
        f"Copyright (c) {shop}. All rights reserved.",
        f"Questions: {contact}" if contact else
        f"Questions: please message {shop} through the shop where you bought this pattern.",
    ]


def _terms_page(pw: float, ph: float, extra: tuple[str, ...] = (), seller: dict | None = None) -> Page:
    """利用の決まり。seller（売る人の名前・完成品の扱い・問い合わせ先）があれば、その名前を入れた本番の英文。
    無ければ**仮の英文**（売る前に利用者が書き直す、とページに書く）。extra は仮の文の後ろに足す行。"""
    p = Page(pw, ph)
    if seller:
        _header(p, "Terms of use")
        y = MARGIN + 60
        for t in seller_terms(seller):
            p.text(MARGIN + 2, y, "-", size=11)
            for line in wrap(t, 11, pw - 2 * MARGIN - 14):
                p.text(MARGIN + 14, y, line, size=11)
                y += 15
            y += 6
        return p
    _header(p, "Terms of use (DRAFT)")
    y = MARGIN + 60
    p.fill((255, 240, 200))
    p.rect(MARGIN, y - 14, pw - 2 * MARGIN, 44)
    for line in wrap("DRAFT TEXT written by the app as a placeholder. The seller must rewrite this page "
                     "before selling or sharing this pattern.", 11, pw - 2 * MARGIN - 16, bold=True):
        p.text(MARGIN + 8, y + 2, line, size=11, bold=True)
        y += 15
    y += 30
    terms = [
        "This pattern is for personal use. You may print it as many times as you need for your own stitching.",
        "Do not share, copy, resell or redistribute this PDF or the chart, in whole or in part.",
        "Finished pieces: [the seller decides whether finished pieces may be sold, and writes it here].",
        "Copyright (c) [year] [designer name]. All rights reserved.",
        *extra,
    ]
    for t in terms:
        p.text(MARGIN + 2, y, "-", size=11)
        for line in wrap(t, 11, pw - 2 * MARGIN - 14):
            p.text(MARGIN + 14, y, line, size=11)
            y += 15
        y += 6
    return p


def stitch_pdf(index: np.ndarray, palette: list, info: dict, meta: dict, paper: str = DEFAULT_PAPER,
               seller: dict | None = None) -> tuple[bytes, dict]:
    """(PDF のバイト列, 記録 {"paper", "pages", "chart_pages", "cell_pt", "symbols"})。
    index は 1 目 ＝ 1 つの番号（0 は刺さない）、palette は [布の色, 番号 1 の色, …]、info は _stitch.json と同じ中身、
    meta は catalog.json の文様の項目。seller は利用の決まりに入れる売る人（`seller_terms()`。None は仮の英文）。"""
    if paper not in PAPERS:
        raise PatternError(f"知らない紙の大きさです: {paper}（{', '.join(PAPERS)} から選ぶ）")
    colors = info["colors"]
    if len(colors) > len(SYMBOLS):
        raise PatternError(f"PDF の記号は {len(SYMBOLS)} 色までです（今は {len(colors)} 色）")
    pw, ph = PAPERS[paper]
    th, tw = index.shape
    name = ascii_text(meta.get("name_en") or info["motif"])
    short = name.split(" (")[0]
    rows = _thread_rows(colors)
    palette = [tuple(int(v) for v in c) for c in palette]
    sizes = info["sizes"]
    stitches = info["stitches"]
    n_iso = info["isolated"]["count"]
    level = difficulty(len(colors), n_iso, stitches)
    brand = info.get("brand")
    pages: list[Page] = []

    # 1. 表紙
    p = Page(pw, ph)
    y = MARGIN + 30
    for line in wrap(f"{name} Cross Stitch Pattern", 22, pw - 2 * MARGIN, bold=True):
        p.text(MARGIN, y, line, size=22, bold=True)
        y += 27
    box = min(pw - 2 * MARGIN, ph * 0.5)
    cell = box / max(tw, th)
    bx, by = (pw - tw * cell) / 2, y + 10
    draw_cells(p, index, palette, bx, by, cell)
    p.lines([(bx, by, bx + tw * cell, by), (bx + tw * cell, by, bx + tw * cell, by + th * cell),
             (bx + tw * cell, by + th * cell, bx, by + th * cell), (bx, by + th * cell, bx, by)], (120, 120, 120), 0.5)
    y = by + th * cell + 30
    s14 = next(s for s in sizes if s["count"] == 14)
    facts = [
        ("Design size", f"{tw} x {th} stitches"),
        ("Colors", f"{len(colors)}" + (f" ({brand} stranded cotton)" if brand else "")),
        ("Stitches", f"{_fmt_int(stitches)} full cross stitches"),
        ("Level", level),
        ("Finished size", f"{s14['inch'][0]} x {s14['inch'][1]} in ({s14['cm'][0]} x {s14['cm'][1]} cm) on 14-count Aida"),
        ("Fabric", f"Aida in a color close to {info['fabric']} (the background is not stitched)"
         if info["stitch"]["ground"] == "skipped" else f"Aida, any color (every square is stitched)"),
    ]
    for label, value in facts:
        p.text(MARGIN + 40, y, label, size=11, bold=True)
        p.text(MARGIN + 150, y, value, size=11)
        y += 18
    y += 8
    for line in wrap("Colors on screen and in print are approximate. Check each floss against a real color card.",
                     9, pw - 2 * MARGIN):
        p.text(MARGIN + 40, y, line, size=9, rgb=(80, 80, 80))
        y += 12
    pages.append(p)

    # 2. 色の表・大きさ・刺し方
    p = Page(pw, ph)
    _header(p, "Color key and sizes", f"{name}  -  {tw} x {th} stitches")
    y = MARGIN + 62
    cols_x = [MARGIN, MARGIN + 46, MARGIN + 80, MARGIN + 130, MARGIN + 320, MARGIN + 390]
    for x, head in zip(cols_x, ("Symbol", "Color", "DMC" if brand else "No.", "Name", "Stitches", "Used for")):
        p.text(x, y, head, size=9, bold=True)
    p.lines([(MARGIN, y + 4, pw - MARGIN, y + 4)], (0, 0, 0), 0.6)
    y += 8
    for r in rows:
        p.stroke((0, 0, 0), 0.6)
        p.rect(cols_x[0] + 6, y + 2, 16, 16, op="S")
        p.symbols([(cols_x[0] + 14, y + 10 + CAP_HEIGHT * 11.5 / 2, r["symbol"])], 11.5)
        p.fill(r["rgb"])
        p.stroke((120, 120, 120), 0.5)
        p.rect(cols_x[1] + 4, y + 2, 16, 16, op="B")
        p.text(cols_x[2], y + 14, r["dmc"], size=10)
        p.text(cols_x[3], y + 14, r["name"], size=10)
        p.text(cols_x[4] + 40, y + 14, _fmt_int(r["stitches"]), size=10, align="right")
        p.text(cols_x[5], y + 14, r["use"], size=10)
        y += 22
    p.lines([(MARGIN, y + 2, pw - MARGIN, y + 2)], (0, 0, 0), 0.6)
    y += 18
    p.text(MARGIN, y, f"Total: {_fmt_int(stitches)} stitches.  Single isolated stitches: {n_iso}.", size=10)
    y += 14
    p.text(MARGIN, y, "Blank squares are not stitched (the fabric shows)." if info["stitch"]["ground"] == "skipped"
           else "Every square is stitched.", size=10)
    y += 30
    y = _sizes_block(p, y, sizes, pw)
    y += 18
    p.text(MARGIN, y, "How to stitch", size=12, bold=True)
    y += 16
    tips = [
        "Find the center of the fabric and start from the center of the chart (marked by the red arrows).",
        "Each square of the chart is one full cross stitch. Bold lines mark every 10 stitches.",
        "Use 2 strands on 14 and 16 count, and 1 or 2 strands on 18 count.",
        "Make every top stitch lean the same way so the finished piece looks even.",
        "Page 3 shows the chart in color. The symbol chart follows on the next pages.",
    ]
    for t in tips:
        lines = wrap(t, 10, pw - 2 * MARGIN - 14)
        p.text(MARGIN + 2, y, "-", size=10)
        for line in lines:
            p.text(MARGIN + 14, y, line, size=10)
            y += 14
        y += 2
    y += 16
    meaning = meta.get("meaning_en")
    if meaning:
        p.text(MARGIN, y, "About the pattern", size=12, bold=True)
        y += 16
        for line in wrap(meaning, 10, pw - 2 * MARGIN):
            p.text(MARGIN, y, line, size=10)
            y += 14
        y += 4
    for line in wrap("This design was drawn with code from a traditional pattern. No generative AI was used.",
                     10, pw - 2 * MARGIN):
        p.text(MARGIN, y, line, size=10)
        y += 14
    y += 6
    for line in wrap("Colors on screen and in print are approximate. The color swatches are a guide only; "
                     "check each floss against a real color card.", 9, pw - 2 * MARGIN):
        p.text(MARGIN, y, line, size=9, rgb=(80, 80, 80))
        y += 12
    pages.append(p)

    # 3. 色付きの図（1 ページ）
    p = Page(pw, ph)
    _header(p, "Color chart", f"{name}  -  {tw} x {th} stitches. For viewing on a screen; use the symbol chart to stitch.")
    ax, ay, aw, ah = chart_area(pw, ph)
    cell = min(aw / tw, ah / th, CHART_MAX_CELL)
    draw_chart(p, index, ax, ay, cell, 0, 0, tw, th, mode="color", palette=palette, symbols=SYMBOLS)
    pages.append(p)

    # 4. 記号の図
    cell, parts = chart_layout(tw, th, pw, ph)
    for i, (c0, r0, cols, rows_) in enumerate(parts, start=1):
        p = Page(pw, ph)
        part = f" - part {i} of {len(parts)}" if len(parts) > 1 else ""
        key = "   ".join(f"{r['symbol']} = {r['dmc'] if r['dmc'] != '-' else r['name']}" for r in rows)
        _header(p, f"Symbol chart{part}",
                f"Columns {c0 + 1}-{c0 + cols}, rows {r0 + 1}-{r0 + rows_} of {tw} x {th}.   Key: {key}")
        ax, ay = chart_area(pw, ph)[:2]
        draw_chart(p, index, ax, ay, cell, c0, r0, cols, rows_, mode="symbol", palette=palette, symbols=SYMBOLS)
        pages.append(p)

    # 5. 利用の決まり（seller が無ければ仮の英文）
    pages.append(_terms_page(pw, ph, seller=seller))

    for i, pg in enumerate(pages, start=1):
        _footer(pg, short, i, len(pages))
    record = {"paper": paper, "pages": len(pages), "chart_pages": len(parts), "cell_pt": round(cell, 2),
              "level": level, "symbols": {str(k + 1): SYMBOLS[k] for k in range(len(colors))},
              "terms": "final" if seller else "draft"}
    return build_pdf(pages, f"{name} Cross Stitch Pattern"), record


# ---- 配色の組の図案（--stitch-set） ----

SET_SYMBOLS = ("X", "O")      # 柄・縁（配色が違っても記号は同じ）
SET_PER_PAGE = 6              # 配色の表の 1 ページの数
STITCHES_PER_SKEIN = 1400     # 糸 1 束（8 m・6 本どり）で刺せる目の数の目安（14 カウント・2 本どり。少なめに見積もる）
SKEIN_SPARE_TENTHS = 11      # 1 割の余り（10 分の 11 倍）


def _dmc(code: str) -> str:
    return code.upper() if code in ("blanc", "ecru") else code


def skeins(stitches: int) -> int:
    """糸の束の数の目安（14 カウント・2 本どり、1 割の余りを足して切り上げ。目が無ければ 0）。"""
    if stitches <= 0:
        return 0
    return max(1, -(-(stitches * SKEIN_SPARE_TENTHS) // (STITCHES_PER_SKEIN * 10)))


def _bullets(p: Page, y: float, items, width: float, size: float = 10) -> float:
    for t in items:
        p.text(MARGIN + 2, y, "-", size=size)
        for line in wrap(t, size, width - 14):
            p.text(MARGIN + 14, y, line, size=size)
            y += size + 4
        y += 2
    return y


def _swatch(p: Page, x, y, rgb, size=11.0):
    p.fill(rgb)
    p.stroke((120, 120, 120), 0.5)
    p.rect(x, y, size, size, op="B")


def set_pdf(index: np.ndarray, colorways: list[dict], counts: dict, info: dict, meta: dict, about: str,
            cover: np.ndarray, cell_index: np.ndarray, title_en: str, paper: str = DEFAULT_PAPER,
            seller: dict | None = None) -> tuple[bytes, dict]:
    """配色の組の図案の PDF（(バイト列, 記録)）。index は 1 が柄・2 が縁のマス目、cover は表紙の絵（RGB の uint8）、
    cell_index は表紙の見本の四角のマス目（配色の表の小さな見本に使う）。"""
    if paper not in PAPERS:
        raise PatternError(f"知らない紙の大きさです: {paper}（{', '.join(PAPERS)} から選ぶ）")
    pw, ph = PAPERS[paper]
    th, tw = index.shape
    name = ascii_text(meta.get("name_en") or info["motif"])
    short = name.split(" (")[0]
    has_border = counts["border"] > 0
    stitches = counts["figure"] + counts["border"]
    sizes = info["sizes"]
    n_iso = info["isolated"]["count"]
    level = difficulty(2 if has_border else 1, n_iso, stitches)
    n_cw = len(colorways)
    pages: list[Page] = []
    width = pw - 2 * MARGIN

    # 1. 表紙（表紙の画像と、図案の要点）
    p = Page(pw, ph)
    side = min(width, ph * 0.62)
    p.image((pw - side) / 2, MARGIN, side, side, cover)
    y = MARGIN + side + 30
    p.text(MARGIN, y, f"{short} Cross Stitch Pattern  -  {title_en}", size=16, bold=True)
    y += 24
    s14 = next(s for s in sizes if s["count"] == 14)
    facts = [
        ("Design size", f"{tw} x {th} stitches ({_fmt_int(stitches)} full cross stitches)"),
        ("Colorways", f"{n_cw}, each with {2 if has_border else 1} DMC stranded cotton colors on Aida"),
        ("Finished size", f"{s14['inch'][0]} x {s14['inch'][1]} in ({s14['cm'][0]} x {s14['cm'][1]} cm) on 14-count Aida"),
        ("Level", level),
    ]
    for label, value in facts:
        p.text(MARGIN + 10, y, label, size=10, bold=True)
        p.text(MARGIN + 100, y, value, size=10)
        y += 15
    y += 6
    for line in wrap("The cover shows digital previews drawn from the chart, not photos of stitched pieces. "
                     "No generative AI was used. Colors on screen and in print are approximate.", 9, width):
        p.text(MARGIN + 10, y, line, size=9, rgb=(80, 80, 80))
        y += 12
    pages.append(p)

    # 2. 文様の由来と、この PDF の中身
    p = Page(pw, ph)
    _header(p, f"About {short}")
    y = MARGIN + 66
    for line in wrap(about, 12, width):
        p.text(MARGIN, y, line, size=12)
        y += 17
    y += 22
    p.text(MARGIN, y, "What is in this pattern", size=12, bold=True)
    y += 18
    overview_page = 3
    first_cw = 4
    cell, parts = chart_layout(tw, th, pw, ph)
    chart_page = first_cw + (n_cw + SET_PER_PAGE - 1) // SET_PER_PAGE
    color_page = chart_page + len(parts)
    sizes_page = color_page + n_cw
    items = [
        f"All {n_cw} colorways side by side, as the finished pieces will look (page {overview_page}).",
        (f"{n_cw} colorways: the fabric, the DMC floss numbers and how many skeins you need for each one "
         f"(from page {first_cw}). They are numbered from left to right and top to bottom, as on the cover."),
        f"One symbol chart for all colorways (page {chart_page}). Stitch X with the pattern floss"
        + (" and O with the border floss" if has_border else "") + " of your colorway.",
        f"A color chart for each colorway (pages {color_page}-{color_page + n_cw - 1}), to see how it will look.",
        f"Finished sizes, fabric to cut, what you need and how to stitch (page {sizes_page}).",
    ]
    y = _bullets(p, y, items, width) + 18
    for t in ("This design was drawn with code from a traditional pattern. No generative AI was used.",
              "The previews are digital images drawn from the chart with the colors of each colorway; they are not photos.",
              "Colors on screen and in print are approximate. Check each floss against a real DMC color card."):
        for line in wrap(t, 9, width):
            p.text(MARGIN, y, line, size=9, rgb=(80, 80, 80))
            y += 12
        y += 3
    pages.append(p)

    # 3. 全部の配色を並べた見本（刺し上がりの見た目。図そのものを配色の色で描く）
    p = Page(pw, ph)
    _header(p, f"All {n_cw} colorways", f"{tw} x {th} stitches.  Each design is drawn from the chart with the colors of its colorway.")
    ov_cols = 3
    ov_rows = (n_cw + ov_cols - 1) // ov_cols
    gap = 14.0
    col_w = (width - gap * (ov_cols - 1)) / ov_cols
    row_h = (ph - (MARGIN + 50) - MARGIN - 10) / ov_rows
    side = min(col_w, row_h - 20)
    ocell = side / max(tw, th)
    for i, cw in enumerate(colorways):
        r, c = divmod(i, ov_cols)
        cx = MARGIN + c * (col_w + gap) + col_w / 2
        top = MARGIN + 50 + r * row_h
        pal = [parse_color(cw["fabric"]["hex"]), parse_color(cw["figure"]["hex"]), parse_color(cw["border"]["hex"])]
        draw_cells(p, index, pal, cx - tw * ocell / 2, top, ocell)
        p.text(cx, top + th * ocell + 12, f"{cw['no']:02d}  {ascii_text(cw['name_en'])}", size=9, align="center")
    pages.append(p)

    # 4. 配色の表（6 通りずつ）
    n_pages = (n_cw + SET_PER_PAGE - 1) // SET_PER_PAGE
    thumb = 92.0
    row_h = (ph - MARGIN - 70 - MARGIN - 20) / SET_PER_PAGE
    for pi in range(n_pages):
        p = Page(pw, ph)
        part = f" ({pi + 1} of {n_pages})" if n_pages > 1 else ""
        _header(p, f"Colorways{part}", f"{tw} x {th} stitches.  X = pattern ({_fmt_int(counts['figure'])} stitches)"
                + (f",  O = border ({_fmt_int(counts['border'])} stitches)." if has_border else "."))
        y = MARGIN + 52
        for cw in colorways[pi * SET_PER_PAGE:(pi + 1) * SET_PER_PAGE]:
            pal = [parse_color(cw["fabric"]["hex"]), parse_color(cw["figure"]["hex"]), parse_color(cw["border"]["hex"])]
            n = cell_index.shape[0]
            draw_cells(p, cell_index, pal, MARGIN, y + 6, thumb / n)
            x = MARGIN + thumb + 18
            p.text(x, y + 20, f"{cw['no']:02d}   {ascii_text(cw['name_en'])}", size=13, bold=True)
            lines = [(None, pal[0], f"Fabric:  {cw['fabric']['name_en']} Aida")]
            sk = skeins(counts["figure"])
            lines.append(("X", pal[1], (f"Pattern:  DMC {_dmc(cw['figure']['floss'])}  {cw['figure']['floss_name']}"
                                        f"  -  {sk} skein{'s' if sk > 1 else ''}")))
            if has_border:
                sk = skeins(counts["border"])
                lines.append(("O", pal[2], (f"Border:  DMC {_dmc(cw['border']['floss'])}  {cw['border']['floss_name']}"
                                            f"  -  {sk} skein{'s' if sk > 1 else ''}")))
            ly = y + 40
            for sym, rgb, text in lines:
                if sym:
                    p.stroke((0, 0, 0), 0.5)
                    p.rect(x, ly - 10, 12, 12, op="S")
                    p.symbols([(x + 6, ly - 4 + CAP_HEIGHT * 8 / 2, sym)], 8)
                _swatch(p, x + 18, ly - 10, rgb)
                p.text(x + 36, ly, text, size=10)
                ly += 17
            p.lines([(MARGIN, y + row_h - 6, pw - MARGIN, y + row_h - 6)], (200, 200, 200), 0.5)
            y += row_h
        p.text(MARGIN, ph - MARGIN - 4, f"Skeins: estimate for 14-count Aida with 2 strands, about "
               f"{_fmt_int(STITCHES_PER_SKEIN)} stitches per 8 m skein, plus 10% spare.", size=8, rgb=(90, 90, 90))
        pages.append(p)

    # 4. 記号の図
    key = "X = pattern floss" + ("   O = border floss" if has_border else "") + "   (DMC numbers: see Colorways)"
    for i, (c0, r0, cols, rows_) in enumerate(parts, start=1):
        p = Page(pw, ph)
        part = f" - part {i} of {len(parts)}" if len(parts) > 1 else ""
        _header(p, f"Symbol chart{part}", f"Columns {c0 + 1}-{c0 + cols}, rows {r0 + 1}-{r0 + rows_} of {tw} x {th}.   {key}")
        ax, ay = chart_area(pw, ph)[:2]
        draw_chart(p, index, ax, ay, cell, c0, r0, cols, rows_, mode="symbol", palette=None, symbols=SET_SYMBOLS)
        pages.append(p)

    # 4b. 配色ごとの色の図（見て確かめる用。図が大きくても 1 ページに収める）
    ax, ay, aw, ah = chart_area(pw, ph)
    ccell = min(aw / tw, ah / th, CHART_MAX_CELL)
    for cw in colorways:
        pal = [parse_color(cw["fabric"]["hex"]), parse_color(cw["figure"]["hex"]), parse_color(cw["border"]["hex"])]
        p = Page(pw, ph)
        sub = f"{cw['fabric']['name_en']} Aida,  X = DMC {_dmc(cw['figure']['floss'])}" + (
            f",  O = DMC {_dmc(cw['border']['floss'])}" if has_border else "") + ".  To see the colors; stitch from the symbol chart."
        _header(p, f"Color chart {cw['no']:02d}  -  {ascii_text(cw['name_en'])}", sub)
        draw_chart(p, index, ax, ay, ccell, 0, 0, tw, th, mode="color", palette=pal, symbols=SET_SYMBOLS)
        pages.append(p)

    # 5. 大きさと刺し方
    p = Page(pw, ph)
    _header(p, "Sizes and how to stitch", f"{short}  -  {tw} x {th} stitches")
    y = MARGIN + 66
    y = _sizes_block(p, y, sizes, pw)
    y += 18
    p.text(MARGIN, y, "What you need", size=12, bold=True)
    y += 16
    y = _bullets(p, y, [
        "Aida fabric in the color of your colorway, cut to the size in the table above.",
        "DMC stranded cotton (6-strand floss) in the colors and skeins listed in Colorways.",
        "A tapestry needle: size 24 for 14-count, size 26 for 16 and 18 count.",
        "An embroidery hoop or frame, and small sharp scissors.",
    ], width) + 14
    p.text(MARGIN, y, "How to stitch", size=12, bold=True)
    y += 16
    tips = [
        "Choose a colorway and get its fabric and floss (see Colorways).",
        "Find the center of the fabric and start from the center of the chart (marked by the red arrows).",
        "Each square of the chart is one full cross stitch. Bold lines mark every 10 stitches.",
        "Blank squares are not stitched: the fabric color is part of the design."
        if info["stitch"]["ground"] == "skipped" else "Every square is stitched.",
        "Use 2 strands on 14 and 16 count, and 1 or 2 strands on 18 count.",
        "Make every top stitch lean the same way so the finished piece looks even.",
        "Start and end each thread by weaving it under stitches on the back; do not tie knots.",
        "When you finish, wash gently by hand if needed and press face down on a towel.",
    ]
    _bullets(p, y, tips, width)
    pages.append(p)

    # 6. 利用の決まり（seller が無ければ仮の英文）
    pages.append(_terms_page(pw, ph, ("Questions: [shop name and how to contact the seller].",), seller=seller))

    for i, pg in enumerate(pages, start=1):
        _footer(pg, short, i, len(pages))
    record = {"paper": paper, "pages": len(pages), "chart_pages": len(parts), "cell_pt": round(cell, 2), "level": level,
              "symbols": {"1": SET_SYMBOLS[0], "2": SET_SYMBOLS[1]} if has_border else {"1": SET_SYMBOLS[0]},
              "cover_px": [int(cover.shape[1]), int(cover.shape[0])], "terms": "final" if seller else "draft"}
    return build_pdf(pages, f"{short} Cross Stitch Pattern - {title_en}"), record
