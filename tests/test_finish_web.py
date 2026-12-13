"""Finish App（仕上げのアプリ。`apps/finish/web/finish-app.html`）のテスト。

画面は JavaScript だけの 1 枚の HTML なので、ここではファイルの形だけを確かめる（動きはヘッドレスブラウザで確かめた）。
"""

import re
from pathlib import Path

from retrocore.sprite.palette import GPL_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "apps" / "finish" / "web" / "finish-app.html"


def _html() -> str:
    return HTML.read_text(encoding="utf-8")


def test_html_is_one_offline_file():
    html = _html()
    assert html.lower().startswith("<!doctype html>")
    # 外のファイル・インターネットを読まない（ダブルクリックで開いて、つながずに動く）
    assert not re.search(r"""<(script|link|img|iframe)[^>]+(src|href)\s*=\s*["']?(https?:)?//""", html, re.I)
    assert "loadPyodide" not in html and "retrocore/" not in html


def test_html_has_the_stage1_tools():
    html = _html()
    for tool in ("pencil", "fill", "rect", "picker", "hand"):
        assert f'data-tool="{tool}"' in html
    for id_ in ("undo", "redo", "zoom", "grid", "before", "palette", "cur-color", "tone-apply", "pal-load", "pal-gpl", "pal-hex",
                "save-png", "save-work"):
        assert f'id="{id_}"' in html


def test_palette_file_matches_sprite_and_still():
    # .gpl の列の数は Sprite App・Still App（retrocore.sprite.palette）と同じ
    m = re.search(r"const GPL_COLUMNS = (\d+);", _html())
    assert m and int(m.group(1)) == GPL_COLUMNS


def test_other_apps_do_not_embed_finish():
    for name in ("sprite/web/sprite-app.html", "still/web/still-app.html", "pattern/web/pattern-app.html"):
        assert "Finish App" not in (ROOT / "apps" / name).read_text(encoding="utf-8")


def test_html_has_the_frame_tools():
    html = _html()
    for id_ in ("frames", "fr-dup", "fr-del", "fr-left", "fr-right", "fr-ms", "fr-play", "onion", "save-gif"):
        assert f'id="{id_}"' in html
    # 作業のファイルは版 2（コマ）を書き、版 1 も読める
    assert 'version: 2' in html and "[1, 2].includes(j.version)" in html


def test_html_has_the_time_palette_gif():
    html = _html()
    for id_ in ("keys", "key-add", "time-steps", "time-hold", "time-loop", "time-play", "time-gif"):
        assert f'id="{id_}"' in html
    assert "palette_keys" in html


def test_html_has_the_sparkle():
    html = _html()
    assert 'data-tool="select"' in html
    for id_ in ("sp-k", "sp-light-cur", "sp-rate", "sp-frames", "sp-make", "sp-info"):
        assert f'id="{id_}"' in html


def test_html_has_the_step_buttons():
    html = _html()
    for id_ in ("st-up", "st-down", "st-all"):
        assert f'id="{id_}"' in html


def test_html_has_what_moved_from_still():
    html = _html()
    for id_ in ("pal-trans", "pal-corners", "sw-add", "sw-clear", "sw-mode", "sw-stagger", "sw-lengths", "sw-make"):
        assert f'id="{id_}"' in html


def test_still_no_longer_has_clear_and_animate():
    assert not (ROOT / "retrocore" / "still" / "clear.py").exists()
    assert not (ROOT / "retrocore" / "still" / "animate.py").exists()
    html = (ROOT / "apps" / "still" / "web" / "template.html").read_text(encoding="utf-8")
    assert 'id="fold-clear"' not in html and 'id="fold-anim"' not in html


def test_html_has_brush_and_clipboard():
    html = _html()
    for id_ in ("brush", "cb-copy", "cb-cut", "cb-paste", "cb-skip"):
        assert f'id="{id_}"' in html


def test_html_has_actual_size_view():
    html = _html()
    for id_ in ("act-view", "act-scale", "act-bg"):
        assert f'id="{id_}"' in html


def test_html_has_rotate():
    html = _html()
    for id_ in ("rot-left", "rot-right", "rot-step", "rot-pivot", "rot-pivot-reset", "rot-smooth", "rot-angle"):
        assert f'id="{id_}"' in html


def test_html_has_place_character():
    html = _html()
    for id_ in ("ch-load", "ch-file", "ch-anim", "ch-place", "ch-x", "ch-y", "ch-flip", "ch-dx", "ch-dy", "ch-len", "ch-make", "ch-clear"):
        assert f'id="{id_}"' in html


def test_html_has_tabs_and_one_frame_time():
    """画面は 3 つのタブ（直す・色・動き）に分け、コマを作る機能の 1 コマの時間は 1 つの欄（mk-ms）にまとめた"""
    html = _html()
    for id_ in ("tab-fix", "tab-color", "tab-move", "pane-fix", "pane-color", "pane-move", "mk-kind", "mk-ms",
                "kind-sparkle", "kind-swap", "kind-char", "kind-time"):
        assert f'id="{id_}"' in html
    for old in ("sp-ms", "sw-ms", "time-step"):
        assert f'id="{old}"' not in html


def test_html_has_resize_and_output_scale():
    html = _html()
    for id_ in ("rs-w", "rs-h", "rs-anchor", "rs-fill", "rs-apply", "out-scale"):
        assert f'id="{id_}"' in html
