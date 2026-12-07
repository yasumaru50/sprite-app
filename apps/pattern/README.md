# Pattern App（文様）

伝統文様（和柄など）を、生成 AI を使わずプログラムで描くアプリです。1 つの文様（形を描くプログラム＋設定）から、

1. **ベクター**: つなぎ目のない SVG のタイルと、高解像度の PNG のタイル（Etsy などで売るベクター素材）
2. **ドット絵のタイル**: 16・32・48 px。縮めるのではなく、ドット単位で直接描く（ツクールなどのマップの床・襖など）

の両方を出します。今は CLI だけです（ブラウザ版は後で）。処理は `retrocore/pattern/`（NumPy と Pillow だけ）。

## 文様

| 名前 | 文様 | 密度（`--density`） | ドット絵 |
| --- | --- | --- | --- |
| `seigaiha` | 青海波（日本） | 1 つの円の輪の数（既定 4。ドット絵は 16 px で 2・32 px で 3・48 px で 4） | 4 の倍数の大きさ |
| `asanoha` | 麻の葉（日本） | 1 つのタイルに何回くり返すか（既定 1） | 8 の倍数で 32 px から（16 px は線が混み合って形が残らないので作らない） |
| `ichimatsu` | 市松（日本） | 同上 | 2 の倍数 |
| `shippo` | 七宝（日本） | 同上 | 2 の倍数 |
| `meander` | メアンダー・雷文（古代ギリシャ） | 同上 | 8 の倍数（8 × 8 マスの鍵の形） |

麻の葉のベクターは本当の正三角形の格子で描くので、タイルは正方形ではありません（横 512・縦 295.6）。
ドット絵は 30° の線を 1:2 の傾きに置き換えて、正方形のタイルに描き直しています。

## 使い方

```bash
python -m apps.pattern list                                   # 文様と配色の一覧
python -m apps.pattern seigaiha                               # → out/pattern/seigaiha.svg ほか
python -m apps.pattern all --out out/pattern/                 # 全部の文様
python -m apps.pattern asanoha --preset shu --out out/pattern/麻の葉_朱
python -m apps.pattern shippo --colors "#203040,#e0d0a0" --pixel-sizes 16,32
python -m apps.pattern meander --palette out/still/部屋.gpl --pick 0,5   # Still で保存したパレットの色
```

色は地と柄の 2 色です。名前の付いた配色（`--preset`。`ai` 藍と生成り（既定）・`sumi` 墨と白・`shu` 生成りと朱・
`matsuba` 松葉色と砂色・`kin` 黒と金）か、2 色の直接の指定（`--colors 地,柄`）か、パレットのファイル（`--palette`。
Still App・Sprite App の `--save-palette` で保存した `.gpl`・`.hex`、見本の `.png`）から選びます。`--pick` を書かないときは、
パレットのいちばん暗い色を地、いちばん明るい色を柄にします。

ほかのオプションと出力のファイルは [docs/cli.md](../../docs/cli.md) の「文様（Pattern App）」にあります。

## 名前・意味・元の資料

文様ごとの名前・読み・英語の名前・意味（日本語と英語。2〜3 文）・元の資料・自分で決めた所（`design_note`）は
`retrocore/pattern/catalog.json` にあり、出力の JSON と説明文の下書き（`<出力名>_description.md`）に入ります。
元の資料はまだ具体的な資料を選んでいないので `checked: false` にしてあり、下書きにも「（要確認）」と出ます。
出品の前に、参考にした資料（The Grammar of Ornament・メトロポリタン美術館の Open Access・NDL イメージバンクなど）を
1 つずつ選んで書いてください（NDL イメージバンクは出典と「加工した」旨の記載が要ります）。

使う文様は権利の問題が少ない物だけにします（古代ギリシャ・古代ケルト・イスラム幾何学・日本の一般的な和柄）。
アイヌ・サーミ・メキシコの先住民の意匠など、使うと問題になる物は入れません（テストが `region` を確かめます）。
