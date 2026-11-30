# Godot 4 のサンプル

Sprite App の出力（動きをまとめたシートの JSON と、素材ごとに別の PNG の `_items.json`）を Godot 4 で読む、いちばん小さなプロジェクトです。
設定は [../README.md](../README.md) の「ゲームで使うときの設定（Godot 4）」と同じにしてあります。

**本物の Godot ではまだ確かめていません**（Godot 4.3 を想定して書いた）。開いてみて動かなかったら、出たエラーの文を教えてください。

## 開き方

1. Godot 4（4.3 以降）を起動し、プロジェクトマネージャーの「Import」（インポート）で、このフォルダの `project.godot` を選ぶ
2. 開くと、最初に PNG の取り込みが走る（数秒）
3. 右上の ▶（F5）で実行する。窓は 960×540（320×180 を 3 倍）

## 見えるもの

- 左: キャラ（`hero.gd`）。idle → walk → jump を **スペース** で切り替える（Enter でもよい）。jump は 1 回で最後のコマで止まる
- 右: 素材 4 つ（`items.gd`）。`props_items.json` を読んで、地面の線の上に左から並べる
- 濃い灰色の横線が地面の線（y = 120）。キャラも素材も、足元がこの線にちょうど乗っていれば正しい

## 確かめること

- ドットがぼやけていない（Default Texture Filter が Nearest になっているか）
- キャラと素材の足元が地面の線にそろっている（キャラは `ground_y`、素材は `pivot` と `ground_y`）
- walk がくり返し、jump が最後のコマで止まる（`loop`）
- 窓の大きさを変えても、2 倍・3 倍など整数倍でだけ広がる（Scale Mode が integer）
- 「出力」の欄に「動き: idle」などと出る

## ファイル

| ファイル | 内容 |
| --- | --- |
| `project.godot` | プロジェクトの設定（Nearest・Snap 2D Transforms to Pixel・320×180・viewport・integer・Compatibility の描画） |
| `main.tscn` | 画面（地面の線・キャラ・素材・説明の文字） |
| `hero.gd` | まとめたシートの JSON から SpriteFrames を作る（[../README.md](../README.md) の GDScript の例に、動きの切り替えを足したもの） |
| `items.gd` | `_items.json` を読んで、素材の PNG を Sprite2D で並べる |
| `sprites/` | 絵と JSON。コードで合成した絵を CLI で変換したもの（`python tools/make_godot_sample.py` で作り直す） |

自分の絵に変えるときは、Sprite App で作ったシートの PNG と JSON（または素材の PNG と `_items.json`）を `sprites/` に入れて、
`Hero` ノードの `Sheet Json`、`Items` ノードの `Items Json` をその JSON に変える（インスペクターで選べる）。PNG は JSON と同じフォルダに置く。

書き出したゲーム（Export）では .json がそのままでは入らないことがある。Export の「Resources」の「Filters to export non-resource files」に `*.json` を足す。
