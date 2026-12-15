"""Unity（VRChat）用の lilToon のマテリアルと .unitypackage を、Unity を使わずに作る。

    from retrocore.pattern.unity import make_liltoon_package
    data = make_liltoon_package("seigaiha", "Seigaiha", colorways, color_pngs, normal_png, mask_png)
    # data: .unitypackage のバイト列（Unity の「Import Package」で読み込める）

**.unitypackage の形**: gzip で固めた tar。1 つのファイル（フォルダも）ごとに GUID の名前のフォルダがあり、中に
`asset`（中身。フォルダには無い）・`asset.meta`（Unity の設定）・`pathname`（`Assets/...` の置き場所）が入る。
日時を固定するので、どこで作っても同じバイト列になる。

**GUID**: 置き場所（`Assets/...`）から決める（`asset_guid()`）。同じ文様・同じ配色をもう一度書き出して読み込むと、
Unity は同じ物として上書きする（重複しない）。

**マテリアル**: lilToon（不透明。`lilToon` シェーダー。GUID は lilToon 2.4.1 の `lts.shader.meta` の値）。
- 配色ごと（`NN_キー.mat`）: メインテクスチャ ＝ 色のテクスチャ、ノーマルマップを有効にして共通の normal を使う
- 色替え用（`00_recolor.mat`）: メインの色 ＝ 地の色（白いテクスチャ）、メインカラー 2nd を有効にして色 ＝ 柄の色、
  マスク ＝ 柄の形（白 ＝ 柄）。インスペクターの 2 つの色を変えるだけで好きな配色にできる
書いていない設定は、Unity が読み込むときに lilToon の既定の値になる（影などは lilToon の既定のまま）。

**テクスチャの設定**（`.meta`）: 色は sRGB、ノーマルマップは「Normal map」、マスクは sRGB を切る。くり返し（Repeat）・
ミップマップあり・ミップマップのストリーミングあり（VRChat の SDK が求める）。最大の大きさは書き出した大きさ。
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile

from PIL import Image

LILTOON_SHADER_GUID = "df12117ecd77c31469c224178886498e"     # lilToon 2.4.1 の Shader/lts.shader.meta（不透明の lilToon）
LILTOON_VERSION = 45                                         # lilToon 2.4.1 の _lilToonVersion（lilConstants.currentVersionValue）
DEFAULT_ROOT = "PatternMaterials"
TAR_MTIME = 1700000000                                       # tar の日時（固定）

_FOLDER_META = """fileFormatVersion: 2
guid: {guid}
folderAsset: yes
DefaultImporter:
  externalObjects: {{}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""

_TEXT_META = """fileFormatVersion: 2
guid: {guid}
TextScriptImporter:
  externalObjects: {{}}
  userData:
  assetBundleName:
  assetBundleVariant:
"""

_MATERIAL_META = """fileFormatVersion: 2
guid: {guid}
NativeFormatImporter:
  externalObjects: {{}}
  mainObjectFileID: 2100000
  userData:
  assetBundleName:
  assetBundleVariant:
"""

_TEXTURE_META = """fileFormatVersion: 2
guid: {guid}
TextureImporter:
  internalIDToNameTable: []
  externalObjects: {{}}
  serializedVersion: 12
  mipmaps:
    mipMapMode: 0
    enableMipMap: 1
    sRGBTexture: {srgb}
    linearTexture: 0
    fadeOut: 0
    borderMipMap: 0
    mipMapsPreserveCoverage: 0
    alphaTestReferenceValue: 0.5
    mipMapFadeDistanceStart: 1
    mipMapFadeDistanceEnd: 3
  bumpmap:
    convertToNormalMap: 0
    externalNormalMap: 0
    heightScale: 0.25
    normalMapFilter: 0
    flipGreenChannel: 0
  isReadable: 0
  streamingMipmaps: 1
  streamingMipmapsPriority: 0
  vTOnly: 0
  ignoreMipmapLimit: 0
  grayScaleToAlpha: 0
  generateCubemap: 6
  cubemapConvolution: 0
  seamlessCubemap: 0
  textureFormat: 1
  maxTextureSize: {size}
  textureSettings:
    serializedVersion: 2
    filterMode: 1
    aniso: 2
    mipBias: 0
    wrapU: 0
    wrapV: 0
    wrapW: 0
  nPOTScale: 1
  lightmap: 0
  compressionQuality: 50
  spriteMode: 0
  spriteExtrude: 1
  spriteMeshType: 1
  alignment: 0
  spritePivot: {{x: 0.5, y: 0.5}}
  spritePixelsToUnits: 100
  spriteBorder: {{x: 0, y: 0, z: 0, w: 0}}
  spriteGenerateFallbackPhysicsShape: 1
  alphaUsage: 0
  alphaIsTransparency: 0
  spriteTessellationDetail: -1
  textureType: {texture_type}
  textureShape: 1
  singleChannelComponent: 0
  flipbookRows: 1
  flipbookColumns: 1
  maxTextureSizeSet: 0
  compressionQualitySet: 0
  textureFormatSet: 0
  ignorePngGamma: 0
  applyGammaDecoding: 0
  swizzle: 50462976
  cookieLightType: 0
  platformSettings:
  - serializedVersion: 3
    buildTarget: DefaultTexturePlatform
    maxTextureSize: {size}
    resizeAlgorithm: 0
    textureFormat: -1
    textureCompression: 1
    compressionQuality: 50
    crunchedCompression: 0
    allowsAlphaSplitting: 0
    overridden: 0
    ignorePlatformSupport: 0
    androidETC2FallbackOverride: 0
    forceMaximumCompressionQuality_BC6H_BC7: 0
  spriteSheet:
    serializedVersion: 2
    sprites: []
    outline: []
    physicsShape: []
    bones: []
    spriteID:
    internalID: 0
    vertices: []
    indices:
    edges: []
    weights: []
    secondaryTextures: []
    nameFileIdTable: {{}}
  mipmapLimitGroupName:
  pSDRemoveMatte: 0
  userData:
  assetBundleName:
  assetBundleVariant:
"""

TEXTURE_KINDS = {"color": (1, 0), "normal": (0, 1), "mask": (0, 0)}    # 種類 → (sRGB, textureType。0 ＝ 既定・1 ＝ ノーマルマップ)


def asset_guid(path: str) -> str:
    """置き場所（Assets/...）から決まる GUID（32 文字の 16 進）。"""
    return hashlib.md5(("pattern-app:" + path).encode("utf-8")).hexdigest()


def folder_meta(guid: str) -> bytes:
    return _FOLDER_META.format(guid=guid).encode("utf-8")


def text_meta(guid: str) -> bytes:
    return _TEXT_META.format(guid=guid).encode("utf-8")


def material_meta(guid: str) -> bytes:
    return _MATERIAL_META.format(guid=guid).encode("utf-8")


def texture_meta(guid: str, kind: str = "color", size: int = 2048) -> bytes:
    srgb, ttype = TEXTURE_KINDS[kind]
    return _TEXTURE_META.format(guid=guid, srgb=srgb, texture_type=ttype, size=size).encode("utf-8")


def _num(v: float) -> str:
    return f"{v:.6g}"


def _color(rgb) -> str:
    r, g, b = (_num(c / 255) for c in rgb)
    return f"{{r: {r}, g: {g}, b: {b}, a: 1}}"


def _tex(guid: str | None) -> str:
    ref = f"{{fileID: 2800000, guid: {guid}, type: 3}}" if guid else "{fileID: 0}"
    return (f"        m_Texture: {ref}\n"
            "        m_Scale: {x: 1, y: 1}\n"
            "        m_Offset: {x: 0, y: 0}\n")


def liltoon_material(name: str, *, main: str | None = None, normal: str | None = None, color=(255, 255, 255),
                     color2nd=None, mask: str | None = None) -> bytes:
    """lilToon（不透明）のマテリアル（.mat の中身）。main・normal・mask はテクスチャの GUID。
    color2nd を渡すと、メインカラー 2nd を有効にして mask（白 ＝ 2nd の色）で重ねる（色替え用）。"""
    texs = {"_MainTex": main}
    floats = {"_lilToonVersion": LILTOON_VERSION}
    colors = {"_Color": color}
    if normal:
        texs["_BumpMap"] = normal
        floats.update({"_UseBumpMap": 1, "_BumpScale": 1})
    if color2nd is not None:
        texs["_Main2ndBlendMask"] = mask
        floats.update({"_UseMain2ndTex": 1, "_Main2ndTexBlendMode": 0, "_Main2ndEnableLighting": 1})
        colors["_Color2nd"] = color2nd
    out = ["%YAML 1.1", "%TAG !u! tag:unity3d.com,2011:", "--- !u!21 &2100000", "Material:",
           "  serializedVersion: 8", "  m_ObjectHideFlags: 0", "  m_CorrespondingSourceObject: {fileID: 0}",
           "  m_PrefabInstance: {fileID: 0}", "  m_PrefabAsset: {fileID: 0}", f"  m_Name: {name}",
           f"  m_Shader: {{fileID: 4800000, guid: {LILTOON_SHADER_GUID}, type: 3}}", "  m_Parent: {fileID: 0}",
           "  m_ModifiedSerializedProperties: 0", "  m_ValidKeywords: []", "  m_InvalidKeywords: []",
           "  m_LightmapFlags: 4", "  m_EnableInstancingVariants: 0", "  m_DoubleSidedGI: 0",
           "  m_CustomRenderQueue: -1", "  stringTagMap: {}", "  disabledShaderPasses: []", "  m_LockedProperties: ",
           "  m_SavedProperties:", "    serializedVersion: 3", "    m_TexEnvs:"]
    text = "\n".join(out) + "\n"
    for k in sorted(texs):
        text += f"    - {k}:\n" + _tex(texs[k])
    text += "    m_Ints: []\n    m_Floats:\n"
    for k in sorted(floats):
        text += f"    - {k}: {_num(floats[k])}\n"
    text += "    m_Colors:\n"
    for k in sorted(colors):
        text += f"    - {k}: {_color(colors[k])}\n"
    text += "  m_BuildTextureStacks: []\n  m_AllowLocking: 1\n"
    return text.encode("utf-8")


def white_png(size: int = 8) -> bytes:
    buf = io.BytesIO()
    Image.new("L", (size, size), 255).save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def unitypackage(assets: list[tuple[str, bytes | None, bytes]]) -> bytes:
    """(置き場所 Assets/..., 中身（フォルダは None）, .meta) の並びから .unitypackage（gzip の tar）を作る。
    .meta の guid の行と、置き場所から決まる GUID が同じであること。"""
    tbuf = io.BytesIO()
    with tarfile.open(fileobj=tbuf, mode="w", format=tarfile.USTAR_FORMAT) as tar:
        def add(name: str, data: bytes | None):
            info = tarfile.TarInfo(name)
            info.mtime = TAR_MTIME
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            if data is None:
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            else:
                info.mode = 0o644
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        for path, data, meta in sorted(assets, key=lambda a: asset_guid(a[0])):
            guid = asset_guid(path)
            if f"guid: {guid}\n".encode() not in meta:
                raise ValueError(f".meta の GUID が置き場所と合いません: {path}")
            add(guid, None)
            if data is not None:
                add(f"{guid}/asset", data)
            add(f"{guid}/asset.meta", meta)
            add(f"{guid}/pathname", path.encode("utf-8"))
    out = io.BytesIO()
    with gzip.GzipFile(fileobj=out, mode="wb", mtime=0, compresslevel=9, filename="") as gz:
        gz.write(tbuf.getvalue())
    return out.getvalue()


def make_liltoon_package(motif: str, title: str, colorways: list[dict], color_pngs: list[bytes], normal_png: bytes,
                         mask_png: bytes, size: int, readme: str = "", root: str = DEFAULT_ROOT) -> tuple[bytes, dict]:
    """色違いの lilToon マテリアル集の .unitypackage。
    colorways は {"no", "key", "ground", "figure"}（色は "#rrggbb"）の並び、color_pngs は同じ順の色のテクスチャ。
    返す物: (.unitypackage のバイト列, 中身の一覧 {"root", "materials", "textures"})。"""
    if len(colorways) != len(color_pngs):
        raise ValueError("配色と色のテクスチャの数が合いません")
    base = f"Assets/{root}/{title}"
    assets: list[tuple[str, bytes | None, bytes]] = []

    def folder(path):
        assets.append((path, None, folder_meta(asset_guid(path))))

    def texture(name, data, kind):
        path = f"{base}/Textures/{name}"
        assets.append((path, data, texture_meta(asset_guid(path), kind, size)))
        return asset_guid(path)

    def material(name, data):
        path = f"{base}/Materials/{name}.mat"
        assets.append((path, data, material_meta(asset_guid(path))))
        return path

    for p in (f"Assets/{root}", base, f"{base}/Textures", f"{base}/Materials"):
        folder(p)
    normal = texture(f"{motif}_normal.png", normal_png, "normal")
    mask = texture(f"{motif}_mask.png", mask_png, "mask")
    white = texture(f"{motif}_white.png", white_png(), "color")
    mats = []
    first = colorways[0]
    name = f"{motif}_00_recolor"
    mats.append(material(name, liltoon_material(name, main=white, normal=normal, color=_rgb(first["ground"]),
                                                color2nd=_rgb(first["figure"]), mask=mask)))
    texs = [f"{base}/Textures/{motif}_normal.png", f"{base}/Textures/{motif}_mask.png"]
    for c, png in zip(colorways, color_pngs):
        stem = f"{motif}_{c['no']:02d}_{c['key']}"
        main = texture(f"{stem}.png", png, "color")
        texs.append(f"{base}/Textures/{stem}.png")
        mats.append(material(stem, liltoon_material(stem, main=main, normal=normal)))
    if readme:
        path = f"{base}/README.txt"
        assets.append((path, readme.encode("utf-8"), text_meta(asset_guid(path))))
    return unitypackage(assets), {"root": base, "materials": mats, "textures": texs}


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def read_unitypackage(data: bytes) -> dict[str, dict]:
    """.unitypackage を読む（テスト・確かめ用）。置き場所 → {"guid", "asset", "meta"}。"""
    out: dict[str, dict] = {}
    by_guid: dict[str, dict] = {}
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(data)), mode="r") as tar:
        for m in tar.getmembers():
            if not m.isfile():
                continue
            guid, _, part = m.name.partition("/")
            by_guid.setdefault(guid, {"guid": guid})[part] = tar.extractfile(m).read()
    for guid, d in by_guid.items():
        out[d["pathname"].decode("utf-8")] = {"guid": guid, "asset": d.get("asset"), "meta": d["asset.meta"]}
    return out
