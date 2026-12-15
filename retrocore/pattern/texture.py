"""3D 用の生地のテクスチャ（VRChat の lilToon・Unity・Blender など）: つなぎ目のない色の PNG と、同じ形のノーマルマップ・ハイトマップ。

    from retrocore.pattern.texture import make_textures
    files, info = make_textures(vec, colors, sizes=(1024, 2048))
    # files: {"1024/color.png": ..., "1024/normal.png": ..., "1024/height.png": ..., "preview.png": ..., ...}

**正方形にそろえる**: 3D のテクスチャは正方形（1024・2048 など 2 の累乗）が使いやすい。縦横の比が 1 でない文様
（麻の葉・鱗など）は、タイルを横 nx・縦 ny 個並べて正方形にいちばん近くなる数を選び（`fit_repeat()`。各 12 個まで）、
正方形に合わせて少し伸び縮みさせる（伸び縮みの割合は info の `stretch_pct`。例 鱗は 6 × 7 個で約 1%）。
縮めるときは端を反対側の端の絵でつないでから縮めるので、並べてもつなぎ目は出ない。

**ハイトマップ**: 柄（番号 1）を高く、地を低くした灰色の絵（白 = 高い）。柄の形をぼかして（端は反対側とつなげて
ぼかすのでつなぎ目なし）、刺しゅう糸や織りの盛り上がりのような、なだらかな縁にする。ぼかしの幅はテクスチャの幅に
対する割合なので、1024 と 2048 で同じ見た目になる。`sunken=True` で柄を低く（彫ったように）する。

**ノーマルマップ**: ハイトマップの傾きから作る。既定は OpenGL 形式（緑 = 上向き。Unity・lilToon・Blender）。
`directx=True` で DirectX 形式（緑を反転。Unreal など）。`strength` で凹凸の強さ（既定 1）。

形（ハイト・ノーマル）は配色によらないので、色違いのまとめでは大きさごとに 1 枚ずつ作る。
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image

from . import render

DEFAULT_TEXTURE_SIZES = (1024, 2048)
MIN_TEXTURE = 64
MAX_TEXTURE = 4096
MAX_REPEAT = 12
BLUR = 0.0025              # ハイトマップのぼかし（ガウスの σ。テクスチャの幅に対する割合）
DEPTH = 0.004              # 凹凸の深さ（テクスチャの幅に対する割合。strength 1 のとき）
MASK_COLORS = ((0, 0, 0), (255, 255, 255))
PREVIEW_W, PREVIEW_H = 1200, 900


class TextureError(ValueError):
    pass


def fit_repeat(width: float, height: float, min_repeat: int = 1, max_repeat: int = MAX_REPEAT) -> tuple[int, int, float]:
    """タイルを横 nx・縦 ny 個並べたとき、正方形にいちばん近くなる (nx, ny, 伸び縮みの割合 %)。
    伸び縮みが 0.5% 以内なら、並べる数の少ない方を選ぶ。横は min_repeat 個以上。"""
    best = None
    for nx in range(max(1, min_repeat), max_repeat + 1):
        for ny in range(1, max_repeat + 1):
            err = abs(math.log(nx * width / (ny * height)))
            key = (round(err / math.log(1.005)) if err > math.log(1.005) else 0, nx * ny)
            if best is None or key < best[0]:
                best = (key, nx, ny, err)
    _, nx, ny, err = best
    return nx, ny, round((math.exp(err) - 1) * 100, 2)


def _resize_wrap(arr: np.ndarray, size: int) -> np.ndarray:
    """つながった絵（並べるとつながる）を size × size に。端を反対側の絵で足してから縮めるので、縮めた後もつながる。"""
    h, w = arr.shape[:2]
    if (h, w) == (size, size):
        return arr
    pad = max(4, int(math.ceil(3 * max(w, h) / size)) + 2)     # LANCZOS（3 画素）が縮めた後で届く範囲
    big = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    img = Image.fromarray(big).resize((size, size), Image.LANCZOS, box=(pad, pad, pad + w, pad + h))
    return np.asarray(img, dtype=np.uint8)


def texture_rgb(vec, colors, size: int, nx: int, ny: int) -> np.ndarray:
    """タイルを nx × ny 個並べた、size × size のつなぎ目のない絵（RGB）。"""
    width, height, prims = vec
    tw = max(16, int(math.ceil(size / nx)))
    tile = render.raster_tile(width, height, prims, colors, tw)
    return _resize_wrap(np.tile(tile, (ny, nx, 1)), size)


def _blur_wrap(a: np.ndarray, sigma: float) -> np.ndarray:
    """端をつなげたガウスぼかし（FFT。並べたときにつなぎ目が出ない）。"""
    if sigma <= 0:
        return a
    h, w = a.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    kernel = np.exp(-2 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))
    return np.fft.irfft2(np.fft.rfft2(a) * kernel, s=(h, w))


def height_field(vec, size: int, nx: int, ny: int, blur: float = BLUR, sunken: bool = False) -> np.ndarray:
    """0〜1 の高さ（float64）。柄が 1（sunken なら 0）。"""
    mask = texture_rgb(vec, MASK_COLORS, size, nx, ny)[..., 0].astype(np.float64) / 255
    if sunken:
        mask = 1 - mask
    h = _blur_wrap(mask, blur * size)
    lo = float(h.min())
    figure = h[mask > 0.5]
    # 細い線は、ぼかすと山が低くなる。柄の中の高い方（75%）を 1 にそろえ、上は平らに切る（線の太さによらず同じ高さ）
    hi = float(np.percentile(figure, 75)) if figure.size else float(h.max())
    if hi - lo <= 1e-9:
        return np.zeros_like(h)
    return np.clip((h - lo) / (hi - lo), 0, 1)


def normal_from_height(h: np.ndarray, strength: float = 1.0, directx: bool = False) -> np.ndarray:
    """高さからノーマルマップ（RGB の uint8）。傾きは端を反対側とつなげて取る（並べてもつながる）。"""
    size = h.shape[1]
    k = DEPTH * strength * size / 2           # 高さ 0〜1 を、幅に対する DEPTH の深さにしたときの傾き（中心差分）
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * k
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * k     # 下向き（画像の行が増える向き）の傾き
    nx_, ny_ = -dx, dy                        # OpenGL: 緑 = 上向き
    if directx:
        ny_ = -ny_
    nz = np.ones_like(h)
    n = np.stack([nx_, ny_, nz], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.clip(np.round((n * 0.5 + 0.5) * 255), 0, 255).astype(np.uint8)


def mask_png(vec, size: int, nx: int, ny: int) -> bytes:
    """柄の形（白 ＝ 柄・黒 ＝ 地。8 ビットの灰色）。色のテクスチャと同じ並べ方・大きさ（lilToon の色替え用のマスク）。"""
    import io
    mask = texture_rgb(vec, MASK_COLORS, size, nx, ny)[..., 0]
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(mask), mode="L").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def height_png(h: np.ndarray) -> bytes:
    import io
    buf = io.BytesIO()
    Image.fromarray(np.clip(np.round(h * 255), 0, 255).astype(np.uint8), mode="L").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


# ---- 見本（光を当てた板） ----

def _sample(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """くり返しのある双一次の読み取り（u・v は 0〜1 で 1 回分。外は折り返す）。"""
    th, tw = tex.shape[:2]
    x = (u % 1.0) * tw - 0.5
    y = (v % 1.0) * th - 0.5
    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = (x - x0)[..., None]
    fy = (y - y0)[..., None]
    x0i = x0.astype(np.intp) % tw
    y0i = y0.astype(np.intp) % th
    x1i = (x0i + 1) % tw
    y1i = (y0i + 1) % th
    t = tex.astype(np.float64)
    a = t[y0i, x0i] * (1 - fx) + t[y0i, x1i] * fx
    b = t[y1i, x0i] * (1 - fx) + t[y1i, x1i] * fx
    return a * (1 - fy) + b * fy


def shaded_plane(color: np.ndarray, normal: np.ndarray, repeat: float = 2.0, width: int = PREVIEW_W,
                 height: int = PREVIEW_H, ss: int = 2) -> np.ndarray:
    """テクスチャを貼った板（絵の全体に広がる床のような板）を斜め上から見て、左上から光を当てた絵（RGB）。ノーマルマップ（OpenGL 形式）で陰が付く。"""
    W, H = width * ss, height * ss
    # カメラ: 板（z = 0）を斜め上から見る
    eye = np.array([0.0, -1.7, 2.1])
    target = np.array([0.0, 0.45, 0.0])
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    fov = math.tan(math.radians(24))
    px = (np.arange(W) + 0.5) / W * 2 - 1
    py = 1 - (np.arange(H) + 0.5) / H * 2
    sx = px[None, :] * fov * W / H
    sy = py[:, None] * fov
    d = fwd[None, None, :] + sx[..., None] * right[None, None, :] + sy[..., None] * up[None, None, :]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    t = -eye[2] / np.minimum(d[..., 2], -1e-6)
    hit = eye[None, None, :] + t[..., None] * d
    inside = d[..., 2] < -1e-3                            # 絵の全体が板（上の端も板が見える向き）
    u = hit[..., 0] / 3.2 * repeat
    v = -hit[..., 1] / 3.2 * repeat                      # 画像の上 ＝ 板の奥
    albedo = _sample(color, u, v) / 255
    nm = _sample(normal, u, v) / 255 * 2 - 1
    # 接空間（u ＝ +x、緑（上）＝ +y（奥）、z ＝ 板の上向き）
    n = np.stack([nm[..., 0], nm[..., 1], nm[..., 2]], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = np.array([-0.55, 0.45, 0.7])
    light /= np.linalg.norm(light)
    lam = np.clip(n @ light, 0, 1)
    view = -d
    half = view + light[None, None, :]
    half /= np.linalg.norm(half, axis=-1, keepdims=True)
    spec = np.clip(np.sum(n * half, axis=-1), 0, 1) ** 24 * 0.18
    shade = albedo * (0.38 + 0.72 * lam[..., None]) + spec[..., None]
    fog = np.clip((t - 3.0) / 10, 0, 0.35)[..., None]          # 奥を少し白っぽく（遠近感）
    shade = shade * (1 - fog) + 0.95 * fog
    bg = np.linspace(0.97, 0.88, H)[:, None, None] * np.ones((1, W, 3))
    img = np.where(inside[..., None], shade, bg)
    img = np.clip(np.round(img * 255), 0, 255).astype(np.uint8)
    return np.asarray(Image.fromarray(img).resize((width, height), Image.BOX), dtype=np.uint8)


def preview_image(color: np.ndarray, normal: np.ndarray, height: np.ndarray) -> np.ndarray:
    """出品用の見本（RGB）: 上に光を当てた板、下に 色・ノーマル・ハイト の 3 枚を並べる。"""
    plane = shaded_plane(color, normal)
    gap = 16
    th = (PREVIEW_W - gap * 4) // 3
    thumbs = [color, normal, np.repeat(np.round(height * 255).astype(np.uint8)[..., None], 3, axis=2)]
    out = np.full((PREVIEW_H + th + gap * 2, PREVIEW_W, 3), 255, np.uint8)
    out[:PREVIEW_H] = plane
    x = gap
    for t in thumbs:
        small = np.asarray(Image.fromarray(t).resize((th, th), Image.LANCZOS), dtype=np.uint8)
        out[PREVIEW_H + gap:PREVIEW_H + gap + th, x:x + th] = small
        x += th + gap
    return out


# ---- まとめて作る ----

def validate_sizes(sizes) -> tuple[int, ...]:
    sizes = tuple(int(s) for s in sizes)
    if not sizes:
        raise TextureError("テクスチャの大きさを 1 つ以上書いてください")
    for s in sizes:
        if not MIN_TEXTURE <= s <= MAX_TEXTURE:
            raise TextureError(f"テクスチャの大きさは {MIN_TEXTURE}〜{MAX_TEXTURE} にしてください（{s}）")
    if len(set(sizes)) != len(sizes):
        raise TextureError("同じテクスチャの大きさが 2 回あります")
    return sizes


def make_shape_maps(vec, sizes, min_repeat: int = 1, strength: float = 1.0, directx: bool = False,
                    sunken: bool = False) -> tuple[dict[str, bytes], dict, dict]:
    """配色によらない、大きさごとのノーマルマップ・ハイトマップ。
    返す物: (files {"<大きさ>/normal.png": ...}, info, 見本用の配列 {"normal": ..., "height": ...}（いちばん小さい大きさ）)。"""
    sizes = validate_sizes(sizes)
    if not 1 <= min_repeat <= MAX_REPEAT:
        raise TextureError(f"テクスチャの横に並べる数は 1〜{MAX_REPEAT} にしてください")
    if not 0 < strength <= 10:
        raise TextureError("ノーマルマップの強さは 0 より大きく 10 以下にしてください")
    width, height, _ = vec
    nx, ny, stretch = fit_repeat(width, height, min_repeat)
    files: dict[str, bytes] = {}
    arrays: dict = {}
    for size in sorted(sizes):
        h = height_field(vec, size, nx, ny, sunken=sunken)
        nm = normal_from_height(h, strength, directx)
        files[f"{size}/normal.png"] = render.encode_png(nm)
        files[f"{size}/height.png"] = height_png(h)
        if not arrays:
            arrays = {"normal": normal_from_height(h, strength, False), "height": h, "size": size}
    info = {"sizes": list(sizes), "tiles": [nx, ny], "stretch_pct": stretch, "normal": "directx" if directx else "opengl",
            "strength": strength, "relief": "sunken" if sunken else "raised"}
    return files, info, arrays


def make_textures(vec, colors, sizes=DEFAULT_TEXTURE_SIZES, min_repeat: int = 1, strength: float = 1.0,
                  directx: bool = False, sunken: bool = False) -> tuple[dict[str, bytes], dict]:
    """1 つの配色の、大きさごとの色・ノーマル・ハイトと見本。files のキーは "<大きさ>/color.png" ほかと "preview.png"。"""
    files, info, arrays = make_shape_maps(vec, sizes, min_repeat, strength, directx, sunken)
    nx, ny = info["tiles"]
    for size in info["sizes"]:
        files[f"{size}/color.png"] = render.encode_png(texture_rgb(vec, colors, size, nx, ny))
    color = texture_rgb(vec, colors, arrays["size"], nx, ny)
    files["preview.png"] = render.encode_png(preview_image(color, arrays["normal"], arrays["height"]))
    return files, info
