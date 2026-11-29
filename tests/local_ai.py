"""手持ちの AI 画像（local_samples/ の ai03〜ai05）を使うテストの共通の部品。

期待値（ハッシュ）は preview/ai-check ブランチの ai-input/ にある画像で作った。置いた画像のバイトが
それと違うとき（別の保存の仕方・別の絵）は、比べても意味がないので飛ばす。
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

LOCAL = Path(__file__).resolve().parent.parent / "local_samples"

# preview/ai-check の ai-input/ の画像の SHA-256（2026-11-29 の時点）
SHA256 = {
    "ai03": "f626be4f16331189eb31a706855e535c948e2740cf64b96b080f504a54ea436c",
    "ai04": "9e25ad42f8f62ba3276586f58248a4b607c8da8685e77d2d152dce119cc8f706",
    "ai05": "e800470e34b7eec90bd68093cdc940df6b5a1130480c9c715642cb4b3a422ea1",
}


def ai_reason(name: str) -> str | None:
    """使えないときはその理由。使えるときは None。"""
    path = LOCAL / f"{name}.png"
    if not path.exists():
        return f"{path} がありません（手持ちの AI 画像で確かめるときだけ。preview/ai-check の ai-input/ にある）"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        return f"{path} が preview/ai-check の ai-input/ の画像と違います（期待値はその画像で作った）"
    return None


def ai_path(name: str) -> Path:
    """期待値を作った画像があればその場所。無い・違うときはテストを飛ばす。"""
    reason = ai_reason(name)
    if reason:
        pytest.skip(reason)
    return LOCAL / f"{name}.png"
