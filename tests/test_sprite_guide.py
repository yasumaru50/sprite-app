"""Sprite App の「？」の説明の文（retrocore/sprite/guide.py）。ブラウザ版と CLI の --help で共通。"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from apps.sprite import cli
from retrocore.sprite import guide

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "apps" / "sprite" / "web" / "template.html"
sys.path.insert(0, str(ROOT / "tools"))


def _flat(text: str) -> str:
    return re.sub(r"\s+", "", text)


def test_every_item_has_three_lines_and_cli():
    items = guide.spec()["items"]
    assert list(items) == list(guide.ITEMS)
    for key, item in items.items():
        heads = [h for h, _ in item["lines"]]
        assert heads[0] == guide.LEAD_LABELS[guide.ITEMS[key]["kind"]], key
        assert heads[1:] == ["気を付けること", "向いている絵"], key
        assert item["cli"], key
        for _, text in item["lines"]:
            assert text and len(text) <= 60 and "\n" not in text, (key, text)   # 1 行は短く


def test_cli_options_exist():
    main = cli.build_parser()._option_string_actions
    compare = cli.build_compare_parser()._option_string_actions
    for key, item in guide.ITEMS.items():
        text = item["cli"]
        if text.startswith("compare"):   # CLI の compare（サブコマンド）と、その中のオプション
            options = compare
        else:
            options = main
        names = re.findall(r"--[a-z0-9-]+", text)
        assert names or text == "compare", key
        for name in names:
            assert name in options, (key, name)


def test_template_uses_every_item():
    html = TEMPLATE.read_text(encoding="utf-8")
    keys = re.findall(r'data-guide="([a-z_]+)"', html)
    assert len(keys) == len(set(keys))   # 1 つの項目は画面の 1 か所
    assert set(keys) <= set(guide.ITEMS)   # 画面の名前はすべて guide にある
    assert set(keys) == set(guide.ITEMS)   # guide の項目はすべて画面に出る


def test_web_spec_has_the_guide():
    import build_sprite_web
    assert build_sprite_web.settings_spec()["guide"] == guide.spec()


def test_cli_help_uses_same_text():
    flat = _flat(cli.build_parser().format_help()) + _flat(cli.build_compare_parser().format_help())
    for key, item in guide.ITEMS.items():
        assert _flat(item["lead"]) in flat, key
    assert "違いが 10% より大きい" in guide.ITEMS["join_match_height"]["care"]
    assert "10%までのとき" in flat   # % が argparse の書式で壊れない
