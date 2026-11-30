"""Still App の「色を入れ替えて動かす」（retrocore/still/animate.py、`python -m apps.still animate`）のテスト。

- 点滅: 場所の中の並びの最初の色のドットだけが、長さどおりに並びの色を見せる
- 回す: 並びの色のドットが 1 回ごとに次の色へ（向き・長さ）
- ずらす: 塊ごとにそろって変わり、毎回同じ（種で変わる）
- 重なりのエラー・240 コマの上限・新しい色が無いこと・CLI とブラウザ版の関数で同じバイト列・変換の既定の出力は変わらない
テスト画像はコードで合成する。
"""

import base64
import io
import json

import numpy as np
import pytest
from PIL import Image

from apps.still import cli
from int32_numpy import AVAILABLE, emulate_int32
from retrocore.still import animate as am
from retrocore.still.convert import encode_indexed_png

PAL = np.array([[0, 0, 0], [40, 40, 80], [240, 220, 0], [0, 0, 200], [0, 100, 230], [120, 190, 255]], np.uint8)


def night_index() -> np.ndarray:
    """壁（1）に窓（2）が 3 つ、右下に 3 段の水（3・4・5）。"""
    idx = np.ones((20, 30), np.uint8)
    for x in (2, 7, 12):
        idx[2:4, x:x + 2] = 2
    idx[10:20, 20:30] = (np.arange(10)[:, None] % 3 + 3)
    return idx


@pytest.fixture
def night_png() -> bytes:
    return encode_indexed_png(night_index(), PAL)


def frames_of(png, effects, **kw):
    res = am.animate_picture(am.read_picture(png), am.AnimateSettings.from_dict({"effects": effects, **kw}))
    return res


def idx_of(frame: np.ndarray) -> np.ndarray:
    """RGBA のコマを、パレットの番号に戻す（パレットに無い色があれば失敗）。"""
    keys = {tuple(c): i for i, c in enumerate(PAL.tolist())}
    h, w = frame.shape[:2]
    return np.array([[keys[tuple(frame[y, x, :3].tolist())] for x in range(w)] for y in range(h)])


# ---- 入力の読み方 ----

def test_read_indexed_png_keeps_palette_order(night_png):
    pic = am.read_picture(night_png)
    assert pic.indexed and pic.palette.shape == (6, 4)
    assert np.array_equal(pic.palette[:, :3], PAL) and np.array_equal(pic.index, night_index())


def test_read_rgb_png_numbers_colors_dark_first():
    rgb = PAL[night_index()]
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    pic = am.read_picture(buf.getvalue())
    assert not pic.indexed
    lum = pic.palette[:, :3].astype(int).sum(axis=1)
    assert lum[0] == lum.min()                                  # 0 番がいちばん暗い
    assert np.array_equal(pic.palette[pic.index][..., :3], rgb)  # 番号から元の色に戻る


def test_too_many_colors_stops():
    rgb = np.arange(20 * 20 * 3, dtype=np.uint32).reshape(20, 20, 3).astype(np.uint8)
    rgb[..., 0] = np.arange(400).reshape(20, 20) % 256
    rgb[..., 1] = np.arange(400).reshape(20, 20) // 256
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG")
    with pytest.raises(am.AnimateError, match="256 色まで"):
        am.read_picture(buf.getvalue())


# ---- 点滅・回す ----

def test_blink_lengths(night_png):
    res = frames_of(night_png, [{"mode": "blink", "colors": [2, 1], "lengths": [6, 1], "ms": 150}])
    assert res.info["frames"] == 7 and res.info["loop_ms"] == 1050
    windows = [idx_of(f)[2, 2] for f in res.frames]
    assert windows == [2] * 6 + [1]
    for f in res.frames:   # ほかの色は変わらない
        i = idx_of(f)
        keep = night_index() != 2
        assert np.array_equal(i[keep], night_index()[keep])
    assert res.info["gif"]["durations"] == [900, 150]   # 同じ絵のコマはまとめる


def test_blink_only_inside_rect(night_png):
    res = frames_of(night_png, [{"mode": "blink", "colors": [2, 1], "rects": [[0, 0, 5, 5]]}])
    off = idx_of(res.frames[1])
    assert off[2, 2] == 1 and off[2, 7] == 2 and off[2, 12] == 2
    e = res.info["effects"][0]
    assert e["moving"] == 4 and e["outside"][0] == 8


def test_cycle_forward_and_backward(night_png):
    rect = [[20, 10, 10, 10]]
    base = night_index()
    fwd = frames_of(night_png, [{"mode": "cycle", "colors": [3, 4, 5], "rects": rect}])
    bwd = frames_of(night_png, [{"mode": "cycle", "colors": [3, 4, 5], "rects": rect, "direction": "backward"}])
    assert fwd.info["frames"] == 3
    nxt = {3: 4, 4: 5, 5: 3}
    prv = {v: k for k, v in nxt.items()}
    f1, b1 = idx_of(fwd.frames[1]), idx_of(bwd.frames[1])
    assert all(f1[y, x] == nxt[base[y, x]] for y in range(10, 20) for x in range(20, 30))
    assert all(b1[y, x] == prv[base[y, x]] for y in range(10, 20) for x in range(20, 30))
    assert np.array_equal(f1[:10], base[:10])


def test_cycle_lengths_hold_each_step(night_png):
    res = frames_of(night_png, [{"mode": "cycle", "colors": [3, 4, 5], "lengths": [2, 1, 1], "ms": 100}])
    seen = [int(idx_of(f)[10, 20]) for f in res.frames]
    assert seen == [3, 3, 4, 5]


def test_no_new_colors_in_gif(night_png):
    res = frames_of(night_png, [{"mode": "blink", "colors": [2, 0, 1], "stagger": True},
                                {"mode": "cycle", "colors": [3, 4, 5], "ms": 300}])
    gif = Image.open(io.BytesIO(res.gif))
    allowed = {tuple(c) for c in PAL.tolist()}
    for n in range(gif.n_frames):
        gif.seek(n)
        rgba = np.array(gif.convert("RGBA"))
        cols = {tuple(c) for c in rgba[rgba[..., 3] > 0][:, :3].tolist()}
        assert cols <= allowed


# ---- ずらす ----

def test_stagger_blobs_change_together_and_repeat(night_png):
    eff = [{"mode": "blink", "colors": [2, 1], "lengths": [3, 1], "stagger": True, "seed": 5}]
    a = frames_of(night_png, eff)
    b = frames_of(night_png, eff)
    assert a.gif == b.gif and a.info["effects"][0]["blobs"] == 3
    for f in a.frames:   # 1 つの窓（2×2）の 4 ドットはいつも同じ色
        i = idx_of(f)
        for x in (2, 7, 12):
            assert len(set(i[2:4, x:x + 2].ravel().tolist())) == 1
    offs = am.stagger_offsets(np.array([2 * 30 + 2, 2 * 30 + 7, 2 * 30 + 12]), 30, 5, 4)
    assert offs.tolist() == am.stagger_offsets(np.array([62, 67, 72]), 30, 5, 4).tolist()
    seeds = {tuple(am.stagger_offsets(np.arange(0, 300, 7), 30, s, 4).tolist()) for s in range(4)}
    assert len(seeds) > 1   # 種を変えると並びが変わる


def test_label_blobs_four_neighbours():
    idx = np.array([[1, 1, 0, 1],
                    [0, 1, 0, 1],
                    [1, 0, 0, 1],
                    [1, 1, 1, 1]], np.int16)
    lab = am.label_blobs(idx, idx == 1)
    groups = {int(v) for v in lab[idx == 1].tolist()}
    assert len(groups) == 2                   # 斜めだけでつながった所は別の塊
    assert lab[0, 0] == lab[1, 1] == 0 and lab[2, 0] == lab[0, 3]


# ---- 止める・警告 ----

def test_overlap_error_names_effects(night_png):
    with pytest.raises(am.AnimateError, match="効果 1 と効果 2 が同じドット"):
        frames_of(night_png, [{"mode": "blink", "colors": [2, 1]}, {"mode": "cycle", "colors": [2, 3]}])
    # 四角が重なっても、動かすドットが違えばよい
    frames_of(night_png, [{"mode": "blink", "colors": [2, 1]}, {"mode": "cycle", "colors": [3, 4, 5]}])


def test_frame_limit(night_png):
    with pytest.raises(am.AnimateError, match="240 コマまで"):
        frames_of(night_png, [{"mode": "blink", "colors": [2, 1], "ms": 130, "lengths": [7, 1]},
                              {"mode": "cycle", "colors": [3, 4, 5], "ms": 110, "lengths": [3, 2, 1]}])
    times, loop = am.frame_times([am.effect_from_dict({"mode": "blink", "colors": [1, 2], "ms": 100}),
                                  am.effect_from_dict({"mode": "blink", "colors": [3, 4], "ms": 150})])
    assert loop == 600 and times == [0, 100, 150, 200, 300, 400, 450, 500]


def test_warnings(night_png):
    res = frames_of(night_png, [{"mode": "blink", "colors": [0, 1]},
                                {"mode": "cycle", "colors": [3, 4], "rects": [[20, 10, 10, 1]]}])
    w = "\n".join(res.info["warnings"])
    assert "0 番）のドットが無い" in w and "1 色しか無い" in w


def test_bad_settings():
    for bad, msg in (({"effects": []}, "1 つもありません"),
                     ({"effects": [{"mode": "blink", "colors": [1, 2]}] * 5}, "4 つまで"),
                     ({"effects": [{"mode": "blink", "colors": [1]}]}, "2 つ以上"),
                     ({"effects": [{"mode": "blink", "colors": [1, 1]}]}, "同じ番号"),
                     ({"effects": [{"mode": "blink", "colors": [1, 2], "ms": 155}]}, "10 ミリ秒単位"),
                     ({"effects": [{"mode": "blink", "colors": [1, 2], "lengths": [1]}]}, "長さの数"),
                     ({"effects": [{"mode": "cycle", "colors": [1, 2], "stagger": True}]}, "点滅のときだけ"),
                     ({"effects": [{"mode": "x", "colors": [1, 2]}]}, "blink")):
        with pytest.raises(am.AnimateError, match=msg):
            am.AnimateSettings.from_dict(bad)


def test_rect_outside_and_missing_color(night_png):
    with pytest.raises(am.AnimateError, match="はみ出し"):
        frames_of(night_png, [{"mode": "blink", "colors": [2, 1], "rects": [[25, 0, 10, 5]]}])
    with pytest.raises(am.AnimateError, match="パレットにありません"):
        frames_of(night_png, [{"mode": "blink", "colors": [2, 9]}])


def test_parse_effect_text():
    d = am.parse_effect_text("点滅 5,1 長さ 6,1 時間 150 四角 10,20,80,30 四角 0,0,1,1 ずらす 種 3")
    e = am.effect_from_dict(d)
    assert (e.mode, e.colors, e.lengths, e.ms, e.rects, e.stagger, e.seed) == (
        "blink", [5, 1], [6, 1], 150, [[10, 20, 80, 30], [0, 0, 1, 1]], True, 3)
    e2 = am.effect_from_dict(am.parse_effect_text("cycle 8,9,10 ms 100 rect 1,2,3,4 reverse"))
    assert (e2.mode, e2.direction, e2.lengths) == ("cycle", "backward", [1, 1, 1])
    with pytest.raises(am.AnimateError, match="読めません"):
        am.parse_effect_text("点滅 5,1 はやく")


# ---- CLI とブラウザ版 ----

def test_cli_and_web_same_bytes(tmp_path, night_png):
    src = tmp_path / "夜景.png"
    src.write_bytes(night_png)
    out = tmp_path / "o" / "夜景"
    assert cli.main(["animate", str(src), "-e", "点滅 2,1 長さ 3,1 時間 100 四角 0,0,20,10 ずらす",
                     "-e", "回す 3,4,5 時間 200 逆", "--scale", "2", "--out", str(out), "-q"]) == 0
    gif, js = (out.parent / "夜景.gif").read_bytes(), (out.parent / "夜景.json").read_text(encoding="utf-8")
    info = json.loads(js)
    settings = {"effects": info["effects"], "scale": info["scale"]}
    web = json.loads(am.animate_for_web(night_png, "夜景.png", json.dumps(settings)))
    assert web["ok"] and base64.b64decode(web["gif_base64"]) == gif and web["json_text"] == js
    # 画面で保存した設定を --effects で読む
    sfile = tmp_path / "夜景.effects.json"
    sfile.write_text(web["settings_text"], encoding="utf-8")
    out2 = tmp_path / "o2"
    assert cli.main(["animate", str(src), "--effects", str(sfile), "--out", str(out2), "-q"]) == 0
    assert (tmp_path / "o2.gif").read_bytes() == gif
    img = Image.open(io.BytesIO(gif))
    assert img.size == (60, 40) and img.info.get("loop") == 0


def test_cli_errors(tmp_path, night_png, capsys):
    src = tmp_path / "a.png"
    src.write_bytes(night_png)
    assert cli.main(["animate", str(src), "-e", "点滅 2,1", "-e", "回す 2,3", "--out", str(tmp_path / "x")]) == 1
    assert "効果 1 と効果 2" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["animate", str(src), "--out", str(tmp_path / "x")])   # 効果が無い


def test_convert_cli_default_unchanged(tmp_path, night_png):
    """変換（サブコマンドなし）の CLI の出力は前と同じ（animate を足しても変わらない）。"""
    src = tmp_path / "n.png"
    src.write_bytes(encode_indexed_png(np.kron(night_index(), np.ones((4, 4), np.uint8)), PAL))
    assert cli.main([str(src), "--width", "30", "--out", str(tmp_path / "c"), "-q"]) == 0
    from retrocore.still.convert import convert_still_bytes
    out = convert_still_bytes(src.read_bytes(), "n.png", {"width": 30})
    assert (tmp_path / "c.png").read_bytes() == out["png"]


def test_web_source_and_settings(night_png):
    s = json.loads(am.source_for_web(night_png))
    assert s["ok"] and s["width"] == 30 and len(s["palette"]) == 6 and s["palette"][2]["count"] == 12
    r = json.loads(am.settings_read_for_web(json.dumps({"effects": [{"mode": "blink", "colors": [2, 1]}]})))
    assert r["ok"] and r["settings"]["effects"][0]["lengths"] == [1, 1]
    assert not json.loads(am.settings_read_for_web("{"))["ok"]


@pytest.mark.skipif(not AVAILABLE, reason="intp と int64 を区別できない環境（Windows など）")
def test_runs_with_int32_numpy(night_png):
    eff = [{"mode": "blink", "colors": [2, 1], "stagger": True}, {"mode": "cycle", "colors": [3, 4, 5], "ms": 300}]
    expected = frames_of(night_png, eff).gif
    with emulate_int32():
        assert frames_of(night_png, eff).gif == expected
