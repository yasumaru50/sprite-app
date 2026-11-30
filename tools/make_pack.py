"""Sprite App の出力から、売るための素材パック（無料版と完全版のフォルダと ZIP）を作る。

    python tools/make_pack.py pack.json                    # pack.json のある所に <slug>_free/ と <slug>_full/ と ZIP を作る
    python tools/make_pack.py pack.json --out out/pack     # 出力先を変える

設定のファイル（pack.json。パスは pack.json から見た場所）:

    {"pack": {"name": "Tiny Item Shop", "name_ja": "小さな道具屋の小物パック", "slug": "tiny_item_shop",
              "author": "名前", "contact": "https://…", "series": "Tiny Shop", "date": "2026-12-01", "version": "1.0"},
     "items": [{"json": "out/shop2_items.json", "names": ["barrel", "crate", "basket", "sack"], "free": ["barrel", "crate"]}],
     "sheets": [{"json": "out/candle_frames_16x16_4f.json", "name": "candle", "gif": "out/candle.gif", "free": true}],
     "preview": {"scale": 4, "background": "#404040", "gap": 4}}

- `items`: 素材ごとに別の PNG（`--items`）の一覧 `_items.json`。`names` は素材の新しい名前（item01, item02, … の順。無ければ
  `<一覧の名前>_item01` のまま）。`free` は無料版に入れる素材の名前
- `sheets`: シート（コマが並んだ絵・動き・まとめたシート）の JSON。PNG は JSON の `image`。`gif` は任意。`free` が true なら無料版にも入れる
- `preview`: 見本の画像（全部の素材とシートの 1 コマ目を並べて整数倍に拡大）。`background` は "none" で透明

作るもの（無料版も完全版も同じ形。入る素材だけが違う）:

    <slug>_full/
      README.txt            中身と使い方（日本語・英語）
      LICENSE_ja.txt        利用規約（tools/pack_templates/ のひな形の［　］を pack の値で置き換えたもの）
      LICENSE.txt           英語の利用規約
      preview_4x.png        見本（拡大の倍率が名前に入る）
      items/                素材の PNG（1 ドット = 1 画素）と一覧 items.json（Godot の items.gd が読む形）
      sheets/               シートの PNG・JSON（Godot の sprite_sheet.gd が読む形。animations が無ければ足す）・GIF
      godot/                Godot 4 で読むスクリプト（apps/sprite/godot_sample/ の hero.gd・items.gd）
    <slug>_full.zip         上のフォルダの ZIP（中の日時は固定。同じ入力なら同じ ZIP）

素材の絵は拡大・縮小・色の変更をしない（PNG はそのまま写す。見本だけ整数倍に拡大する）。
"""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = ROOT / "tools" / "pack_templates"
GODOT = ROOT / "apps" / "sprite" / "godot_sample"
FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
PLACEHOLDER_RE = re.compile(r"［[^］\n]*］|\[[^\]\n]*\]")


class PackError(ValueError):
    pass


# ---- 設定 ----

def load_config(path: Path) -> dict:
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise PackError(f"設定のファイルを読めません: {path}（{e}）") from e
    pack = cfg.get("pack") or {}
    for key in ("name", "name_ja", "slug", "author", "contact", "series", "date"):
        if not str(pack.get(key, "")).strip():
            raise PackError(f"pack.{key} を書いてください")
    if not NAME_RE.match(pack["slug"]):
        raise PackError(f"pack.slug は英小文字・数字・_・- だけで書いてください: {pack['slug']}")
    if not cfg.get("items") and not cfg.get("sheets"):
        raise PackError("items か sheets に、入れる物を書いてください")
    return cfg


def _name(n: str, where: str) -> str:
    if not isinstance(n, str) or not NAME_RE.match(n):
        raise PackError(f"{where} の名前は英小文字・数字・_・- だけで書いてください（ファイル名になる）: {n!r}")
    return n


def collect(cfg: dict, base: Path) -> tuple[list[dict], list[dict]]:
    """入れる素材とシートの一覧（無料版に入るかの印つき）。"""
    items, sheets, used = [], [], set()

    def take(n, where):
        if n in used:
            raise PackError(f"名前が 2 つあります: {n}（{where}）")
        used.add(n)
        return n

    for g in cfg.get("items") or []:
        src = base / g["json"]
        try:
            info = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise PackError(f"素材の一覧を読めません: {src}（{e}）") from e
        if info.get("kind") != "sprite_items":
            raise PackError(f"素材の一覧（_items.json）ではありません: {src}")
        names = g.get("names")
        stem = src.name[:-len("_items.json")] if src.name.endswith("_items.json") else src.stem
        if names is not None and len(names) != len(info["items"]):
            raise PackError(f"{src.name} の素材は {len(info['items'])} 個ですが、names は {len(names)} 個です")
        free = set(g.get("free") or [])
        group = []
        for k, it in enumerate(info["items"]):
            n = take(_name(names[k] if names else f"{stem}_{it['name']}", src.name), src.name)
            png = src.parent / it["image"]
            if not png.exists():
                raise PackError(f"素材の PNG がありません: {png}")
            group.append({"name": n, "png": png, "free": n in free,
                          "width": it["width"], "height": it["height"], "pivot": it["pivot"], "ground_y": it["ground_y"],
                          **({"canvas": it["canvas"]} if "canvas" in it else {})})
        unknown = free - {it["name"] for it in group}
        if unknown:
            raise PackError(f"{src.name} の free に、names に無い名前があります: {', '.join(sorted(unknown))}")
        items += group
    for s in cfg.get("sheets") or []:
        src = base / s["json"]
        try:
            info = json.loads(src.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            raise PackError(f"シートの JSON を読めません: {src}（{e}）") from e
        if "image" not in info or "frames" not in info:
            raise PackError(f"シートの JSON ではありません: {src}")
        png = src.parent / info["image"]
        if not png.exists():
            raise PackError(f"シートの PNG がありません: {png}")
        gif = base / s["gif"] if s.get("gif") else None
        if gif is not None and not gif.exists():
            raise PackError(f"GIF がありません: {gif}")
        n = take(_name(s.get("name") or src.stem, src.name), src.name)
        sheets.append({"name": n, "json": src, "info": info, "png": png, "gif": gif, "free": bool(s.get("free"))})
    return items, sheets


# ---- 文 ----

def fill_license(text: str, pack: dict, ja: bool) -> str:
    """ひな形の［　］（英語は [ ]）を pack の値で置き換える。残ったらエラー。"""
    if ja:
        pairs = [("［パック名］", pack["name_ja"]), ("［連絡先の URL］", pack["contact"]), ("［連絡先］", f"{pack['contact']} "),
                 ("［名前］", pack["author"]), ("［シリーズ名］", pack["series"]), ("［2026-12-01］", pack["date"])]
    else:
        pairs = [("[Pack name]", pack["name"]), ("[contact URL]", pack["contact"]), ("[contact]", pack["contact"]),
                 ("[name]", pack["author"]), ("[Series name]", pack["series"]), ("[2026-12-01]", pack["date"])]
    for a, b in pairs:
        text = text.replace(a, str(b))
    left = PLACEHOLDER_RE.findall(text)
    if left:
        raise PackError(f"利用規約のひな形に、置き換えていない所があります: {', '.join(left)}")
    return text


def readme_text(pack: dict, items: list[dict], sheets: list[dict], free: bool, preview_name: str) -> str:
    kind_ja, kind_en = ("無料版", "free version") if free else ("完全版", "full version")
    lines = [f"{pack['name_ja']}（{kind_ja}）", f"{pack['name']} ({kind_en})",
             f"作者 / Author: {pack['author']}（{pack['contact']}）", f"版 / Version: {pack.get('version', '1.0')}（{pack['date']}）", "",
             "■ 中身", f"- items/  素材 {len(items)} 点の PNG（1 ドット = 1 画素）と items.json（大きさ・足元の位置）",
             f"- sheets/ 動く物 {len(sheets)} つのシートの PNG・JSON（コマの位置と時間）・GIF",
             "- godot/  Godot 4 で読むスクリプト（items.gd・sprite_sheet.gd）",
             f"- {preview_name} 見本（拡大した物。素材としては items/ と sheets/ を使う）",
             "- LICENSE_ja.txt / LICENSE.txt 利用規約（使う前に読んでください）", "",
             "■ 使い方",
             "- 拡大するときは整数倍（2 倍・3 倍…）で、ぼかさない設定（Nearest / 最近傍）にしてください",
             "- Godot 4: プロジェクトの設定で Default Texture Filter を Nearest に。godot/ のスクリプトを AnimatedSprite2D（sprite_sheet.gd）・",
             "  Node2D（items.gd）に付けて、インスペクターで JSON を選ぶ（PNG は JSON と同じフォルダに置く）", "",
             "■ Contents", f"- items/  {len(items)} prop(s) as PNG (1 dot = 1 pixel) and items.json (size and foot position)",
             f"- sheets/ {len(sheets)} animated sheet(s): PNG, JSON (frame rects and durations) and GIF",
             "- godot/  Godot 4 scripts (items.gd, sprite_sheet.gd)",
             f"- {preview_name} preview (scaled up; use items/ and sheets/ in your project)",
             "- LICENSE.txt / LICENSE_ja.txt license (please read before use)", "",
             "■ How to use",
             "- Scale only by whole numbers (2x, 3x...) with nearest-neighbor filtering",
             "- Godot 4: set Default Texture Filter to Nearest. Attach the scripts in godot/ to an AnimatedSprite2D (sprite_sheet.gd)",
             "  or a Node2D (items.gd) and pick the JSON in the inspector (keep each PNG next to its JSON)", ""]
    if items:
        lines += ["■ 素材 / Props", *[f"- {it['name']} ({it['width']}x{it['height']})" for it in items], ""]
    if sheets:
        lines += ["■ 動く物 / Animations",
                  *[f"- {s['name']} ({s['info']['frame_width']}x{s['info']['frame_height']}, {s['info']['frame_count']} frames)"
                    for s in sheets], ""]
    return "\n".join(lines)


# ---- 絵 ----

def _rgba(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def _parse_color(c: str):
    if c == "none":
        return (0, 0, 0, 0)
    m = re.fullmatch(r"#([0-9a-fA-F]{6})", c or "")
    if not m:
        raise PackError(f"preview.background は #RRGGBB か none で書いてください: {c!r}")
    v = int(m[1], 16)
    return (v >> 16 & 255, v >> 8 & 255, v & 255, 255)


def make_preview(items: list[dict], sheets: list[dict], scale: int, background: str, gap: int,
                 max_width: int = 256) -> Image.Image:
    """素材とシートの 1 コマ目を、足元をそろえて左から並べ（幅 max_width ドットで折り返す）、scale 倍にした画像。"""
    pics = [_rgba(it["png"]) for it in items]
    for s in sheets:
        f = s["info"]["frames"][0]
        pics.append(_rgba(s["png"])[f["y"]:f["y"] + f["height"], f["x"]:f["x"] + f["width"]])
    rows, row, w = [], [], gap
    for p in pics:
        if row and w + p.shape[1] + gap > max_width:
            rows.append(row)
            row, w = [], gap
        row.append(p)
        w += p.shape[1] + gap
    if row:
        rows.append(row)
    W = max(gap + sum(p.shape[1] + gap for p in r) for r in rows)
    H = gap + sum(max(p.shape[0] for p in r) + gap for r in rows)
    canvas = np.zeros((H, W, 4), np.uint8)
    canvas[:] = _parse_color(background)
    y = gap
    for r in rows:
        h = max(p.shape[0] for p in r)
        x = gap
        for p in r:
            top = y + h - p.shape[0]              # 下端（足元）をそろえる
            region = canvas[top:top + p.shape[0], x:x + p.shape[1]]
            mask = p[..., 3:4] > 0
            region[:] = np.where(mask, p, region)  # 半透明は無い前提（Sprite App の出力は 0 か 255）
            x += p.shape[1] + gap
        y += h + gap
    big = canvas.repeat(scale, 0).repeat(scale, 1)
    return Image.fromarray(big, "RGBA")


def _png_bytes(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return buf.getvalue()


# ---- 組み立て ----

def pack_files(cfg: dict, base: Path, free: bool) -> dict[str, bytes]:
    """パックの中身。中のパス（/ 区切り）→ バイト列。"""
    pack = cfg["pack"]
    all_items, all_sheets = collect(cfg, base)
    items = [it for it in all_items if it["free"]] if free else all_items
    sheets = [s for s in all_sheets if s["free"]] if free else all_sheets
    if not items and not sheets:
        raise PackError("無料版に入る物がありません（items の free か sheets の free を書いてください）")
    pv = cfg.get("preview") or {}
    scale = int(pv.get("scale", 4))
    if not 1 <= scale <= 16:
        raise PackError("preview.scale は 1〜16 で書いてください")
    preview_name = f"preview_{scale}x.png"
    out: dict[str, bytes] = {}
    out["README.txt"] = readme_text(pack, items, sheets, free, preview_name).encode("utf-8")
    for fname, ja in (("LICENSE_ja.txt", True), ("LICENSE.txt", False)):
        tpl = base / cfg[f"license_{'ja' if ja else 'en'}"] if cfg.get(f"license_{'ja' if ja else 'en'}") else TEMPLATES / fname
        out[fname] = fill_license(tpl.read_text(encoding="utf-8"), pack, ja).encode("utf-8")
    out[preview_name] = _png_bytes(make_preview(items, sheets, scale, pv.get("background", "#404040"), int(pv.get("gap", 4))))
    if items:
        listing = []
        for it in items:
            out[f"items/{it['name']}.png"] = it["png"].read_bytes()
            listing.append({"name": it["name"], "image": f"{it['name']}.png", "width": it["width"], "height": it["height"],
                            "pivot": it["pivot"], "ground_y": it["ground_y"],
                            **({"canvas": it["canvas"]} if "canvas" in it else {})})
        info = {"version": 1, "kind": "sprite_items", "count": len(listing), "items": listing}
        out["items/items.json"] = (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    for s in sheets:
        info = dict(s["info"])
        info["image"] = f"{s['name']}.png"
        info.pop("source", None)       # 元の画像のファイル名・場所（作る人の手元の情報）は入れない
        info.pop("skipped", None)
        if "animations" not in info:   # 1 つの動きのシートにも、godot/sprite_sheet.gd が読む animations を足す
            ms = [int(f["duration_ms"]) for f in info["frames"]]
            info["animations"] = {s["name"]: {"frames": [int(f["index"]) for f in info["frames"]],
                                              "duration_ms": max(ms, key=ms.count), "loop": bool(info.get("loop", True)),
                                              "row": 0}}
        out[f"sheets/{s['name']}.png"] = s["png"].read_bytes()
        out[f"sheets/{s['name']}.json"] = (json.dumps(info, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        if s["gif"] is not None:
            out[f"sheets/{s['name']}.gif"] = s["gif"].read_bytes()
    out["godot/sprite_sheet.gd"] = _godot_script("hero.gd", "res://sprites/hero_anims_22x28_8f.json",
                                                 "# sheets/ の JSON を読んで再生する（AnimatedSprite2D に付けて、インスペクターで Sheet Json を選ぶ。"
                                                 "スペースで次の動き）\n# Plays a sheet JSON from sheets/ (attach to an AnimatedSprite2D, "
                                                 "pick Sheet Json in the inspector. Space = next animation)\n")
    out["godot/items.gd"] = _godot_script("items.gd", "res://sprites/props_items.json",
                                          "# items/items.json を読んで素材を左から並べる（Node2D に付けて、インスペクターで Items Json を選ぶ）\n"
                                          "# Places the props from items/items.json (attach to a Node2D, pick Items Json in the inspector)\n")
    return out


def _godot_script(name: str, sample_json: str, header: str) -> bytes:
    """apps/sprite/godot_sample/ のスクリプトの、頭のコメントを差し替え、サンプルの JSON の場所を空にしたもの。"""
    text = (GODOT / name).read_text(encoding="utf-8")
    body = text[text.index("extends "):]
    if f'"{sample_json}"' not in body:
        raise PackError(f"{name} にサンプルの JSON の場所がありません（godot_sample を変えたらこの道具も直す）")
    return (header + body.replace(f'"{sample_json}"', '""')).encode("utf-8")


def zip_bytes(files: dict[str, bytes], top: str) -> bytes:
    """日時を固定した ZIP（圧縮なし。同じ中身なら同じバイト列）。中は top/ の下。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
        for name in sorted(files):
            info = zipfile.ZipInfo(f"{top}/{name}", FIXED_DATE_TIME)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, files[name])
    return buf.getvalue()


def build(cfg_path: Path, out_dir: Path | None = None) -> list[Path]:
    cfg = load_config(cfg_path)
    base = cfg_path.parent
    out_dir = out_dir or base
    slug = cfg["pack"]["slug"]
    made = []
    for kind, free in (("free", True), ("full", False)):
        files = pack_files(cfg, base, free)
        top = f"{slug}_{kind}"
        folder = out_dir / top
        if folder.exists():
            shutil.rmtree(folder)
        for name, data in files.items():
            p = folder / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
        z = out_dir / f"{top}.zip"
        z.write_bytes(zip_bytes(files, top))
        made += [folder, z]
    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Sprite App の出力から、売るための素材パック（無料版と完全版）を作る")
    ap.add_argument("config", type=Path, help="設定のファイル（pack.json）")
    ap.add_argument("--out", type=Path, help="出力先のフォルダ（既定は設定のファイルと同じ所）")
    a = ap.parse_args(argv)
    try:
        made = build(a.config, a.out)
    except PackError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 2
    for p in made:
        print(f"  → {p}{'/' if p.is_dir() else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
