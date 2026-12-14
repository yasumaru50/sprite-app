"""Pattern App（文様）用の処理（NumPy と Pillow のみ）。伝統文様を生成 AI を使わずプログラムで描く。

1 つの文様は「形を描くプログラム」と「設定（大きさ・線の太さ・密度・色）」で決まり、同じ元から 2 つの絵を出す。

- `motifs.py`: 文様ごとの形。ベクター用の図形の一覧（`vector()`）と、ドット単位で直接描くドット絵のタイル（`pixel()`）
- `render.py`: SVG（つなぎ目のない 1 枚のタイルと、並べた見本）・高解像度の PNG・インデックスカラーの PNG・並べた見本の画像
- `catalog.py`: 文様ごとの名前・意味・元の資料（`catalog.json`）と、説明文の下書き
- `convert.py`: 入口（設定・色・出力をまとめて作る）
- `colorways.py`: 1 つの文様を配色を変えてまとめて出す（色違いのまとめ売り・デジタルペーパー。配色の一覧は `colorways.json`）
- `stitch.py`: クロスステッチのマス目（1 画素 ＝ 1 目。円・縁・DMC の糸の番号（`floss.json`）・目の数・孤立した目・大きさの表）
- `pdf.py`: 図案の PDF（文字と線で直接書く。英語）
- `beads.py`: マス目から作るビーズ織りの図案（織機・ブリック・ペヨーテ。粒の図と英語の文字の図案）
- `stitched.py`: マス目から描く、刺したように見える見本画像（布の目の上の×の糸・刺しゅう枠。売り場の商品画像用）

Sprite App・Still App の処理は使うだけで、変えない（色のファイルは `retrocore.sprite.palette` で読む）。
"""

from .convert import PatternError, PatternSettings, make_pattern
from .motifs import MOTIFS

__all__ = ["MOTIFS", "PatternError", "PatternSettings", "make_pattern"]
