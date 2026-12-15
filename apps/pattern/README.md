# Pattern App（文様）

伝統文様（和柄など）を、生成 AI を使わずプログラムで描くアプリです。1 つの文様（形を描くプログラム＋設定）から、

1. **ベクター**: つなぎ目のない SVG のタイルと、高解像度の PNG のタイル（Etsy などで売るベクター素材）
2. **ドット絵のタイル**: 16・32・48 px。縮めるのではなく、ドット単位で直接描く（ツクールなどのマップの床・襖など）

の両方を出します。1 つの文様を何十通りもの配色でまとめて出す（色違いのまとめ売り・デジタルペーパー）こともできます。CLI と、ダブルクリックで開くブラウザ版（下の「ブラウザ版」）があります。処理は `retrocore/pattern/`（NumPy と Pillow だけ）。

## ブラウザ版

[`apps/pattern/web/pattern-app.html`](web/pattern-app.html) をダウンロードして、ダブルクリックで開きます（Sprite App・Still App と同じく、中で Python（Pyodide）が動きます。初めの読み込みにインターネットが要ります。絵は外に送りません）。

1. **文様を選ぶ**: 地域ごと（和柄（日本）・古代ギリシャ・イスラム幾何学・ケルト・ヨーロッパの織物・編み物）にまとめた一覧から選びます。見出しを押すと、その地域を開いたり、たたんだりできます（「すべてたたむ」もあります）。一覧の小さな見本は今の色で描きます
2. **色**: 名前の付いた配色（`--preset`）・色を 2 つ選ぶ（`--colors`。配色の一覧から入れることもできる）・パレットのファイル（`--palette`。Still App・Sprite App で保存した `.gpl`・`.hex`・`.png`。色を押して地と柄を選ぶ = `--pick`）
3. **見本**: 選ぶとすぐに、SVG を 4 × 4 に並べた見本と、ドット絵のタイルの見本が出ます。名前・意味・大きさも出ます。細かい設定（`--size`・`--png-width`・`--density`・`--line`・`--dot-line`・`--pixel-sizes`）も変えられます
4. **保存する**: ファイルを 1 つずつか、全部を入れた ZIP で
5. **色違いをまとめて作る**: 配色の一覧（組ごとに折りたためる）から選ぶ・自分の配色を書く・入れ替えた物も足す・デジタルペーパーの大きさと形式を決めて、1 つの ZIP に（`--colorways`・`--colorways-file`・`--swap`・`--paper`・`--zip`）

同じ設定なら、CLI とバイト単位で同じファイルができます（`tests/test_pattern_web.py`）。画面のもとは `apps/pattern/web/template.html` で、`python tools/build_pattern_web.py` で `pattern-app.html` を作り直します（直接編集しない）。

## 文様

| 名前 | 文様 | 密度（`--density`） | ドット絵 |
| --- | --- | --- | --- |
| `seigaiha` | 青海波（日本） | 1 つの円の輪の数（既定 4。ドット絵は 16 px で 2・32 px で 3・48 px で 4） | 4 の倍数の大きさ |
| `asanoha` | 麻の葉（日本） | 1 つのタイルに何回くり返すか（既定 1） | 8 の倍数で 32 px から（16 px は線が混み合って形が残らないので作らない） |
| `ichimatsu` | 市松（日本） | 同上 | 2 の倍数 |
| `shippo` | 七宝（日本） | 同上 | 2 の倍数 |
| `meander` | メアンダー・雷文（古代ギリシャ） | 同上 | 8 の倍数（8 × 8 マスの鍵の形） |
| `uroko` | 鱗（日本） | 同上 | 4 の倍数 |
| `kikko` | 亀甲（日本。中に小さな六角形を重ねた二重の亀甲） | 同上 | 16 の倍数で 32 px から（16 px は内の六角形が描けないので作らない） |
| `kagome` | 籠目（日本） | 同上 | 4 の倍数 |
| `tatewaku` | 立涌（日本） | 同上 | 4 の倍数 |
| `yagasuri` | 矢絣（日本） | 同上 | 4 の倍数 |
| `ajiro` | 網代（日本） | 同上 | 16 の倍数 |
| `higaki` | 檜垣（日本。網代を 45° 回した形） | 同上 | 4 の倍数 |
| `hishi` | 菱（日本。ひし形の格子と、中の塗ったひし形） | 同上 | 4 の倍数で 32 px から（16 px は中のひし形が線にくっつくので作らない） |
| `wachigai` | 輪違い（日本） | 同上 | 2 の倍数 |
| `komochi` | 子持ち格子（日本） | 同上 | 16 の倍数 |
| `amime` | 網目（日本） | 同上 | 4 の倍数 |
| `chidori` | 千鳥格子（ヨーロッパの織物。綾織りの組織から計算） | 同上 | 8 の倍数 |
| `spiral` | 渦のメアンダー（古代ギリシャ。16 × 16 マスで内側へ巻き込む鍵） | 同上 | 16 の倍数 |
| `hexagram` | 六芒星（イスラム幾何学。星のあいだに六角形） | 同上 | 16 の倍数 |
| `star` | 八芒星・星と十字（イスラム幾何学） | 同上 | 4 の倍数 |
| `celtic` | ケルトの組紐・プレイト（ケルト。中世初期） | 同上 | 16 の倍数 |
| `mimasu` | 三枡（日本。大きさの違う正方形を 3 つ入れ子に） | 同上 | 16 の倍数 |
| `sankuzushi` | 算崩し（日本。3 本ずつの棒を横と縦に互い違い） | 同上 | 16 の倍数 |
| `matsukawabishi` | 松皮菱（日本。大きなひし形の上と下に小さなひし形） | 同上 | 16 の倍数 |
| `fundo` | 分銅つなぎ（日本。横向きの分銅を柄・縦向きを地で塗り分け） | 同上 | 4 の倍数 |
| `gyogi` | 行儀（日本。江戸小紋の斜めに並べた点） | 同上（既定 2） | 4 × 密度の倍数 |
| `kanoko` | 鹿の子（日本。真ん中に穴のある絞りの粒。ドット絵は粒を半ドットずらす） | 同上（既定 2） | 4 × 密度の倍数 |
| `kakudoshi` | 角通し（日本。江戸小紋の縦横に並べた小さな四角） | 同上（既定 2） | 8 × 密度の倍数 |
| `octagon` | 八角形と四角形（イスラム幾何学） | 同上 | 16 の倍数で 32 px から（16 px は角が斜めに触れて隙間が切れるので作らない） |
| `herringbone` | ヘリンボーン・杉綾（ヨーロッパの織物。2/2 の綾を 4 本ごとに折り返す） | 同上 | 8 の倍数 |
| `argyle` | アーガイル（ヨーロッパの編み物。ひし形の市松に、色を入れ替えた斜めの線） | 同上 | 4 の倍数で 32 px から（16 px は線がひし形を細かく切るので作らない） |
| `bishamon` | 毘沙門亀甲（日本。亀甲を 3 つずつＹの字にまとめ、内の線を取る） | 同上 | 12 の倍数で 48 px から（16・32 px は作らない） |
| `tasuki` | 襷・二重の菱格子（日本。2 本ずつの 45° の線） | 同上 | 16 の倍数で 32 px から |
| `takijima` | 滝縞（日本。太さ 4・3・2・1 の縦の縞） | 同上 | 16 の倍数 |
| `yoroke` | よろけ縞（日本。揺れる縦の縞） | 同上 | 4 の倍数 |
| `yamamichi` | 山道（日本。45° に折れ曲がる横の縞） | 同上 | 8 の倍数 |
| `same` | 鮫（日本。江戸小紋。青海波と同じ扇の並びに点だけを並べる） | 使わない | 4 の倍数で 48 px から |
| `igeta` | 井桁（日本。絣の「井」の形。1 段おきに半分ずらす） | 同上 | 16 の倍数 |
| `juji` | 十字絣（日本。小さな十字。1 段おきに半分ずらす） | 同上 | 16 の倍数 |
| `gingham` | ギンガムチェック（ヨーロッパの織物。8 本ずつ 2 色の平織り） | 同上 | 16 の倍数 |
| `diamond_twill` | ダイヤモンド・ツイル・菱綾（ヨーロッパの織物。2/2 の綾を縦横に折り返す） | 同上 | 8 の倍数 |
| `celtic_key` | ケルトのキーパターン（ケルト。中世初期。メアンダーの鍵を 45° 回す） | 同上 | 8 の倍数で 32 px から |
| `hanabishi` | 花菱（日本。4 枚の花びらのひし形の花） | 同上 | 4 の倍数で 32 px から |
| `irekobishi` | 入子菱（日本。ひし形の入れ子） | 同上 | 8 の倍数で 32 px から |
| `yukiwa` | 雪輪（日本。縁に 6 つのくぼみのある円） | 同上 | 4 の倍数で 32 px から |
| `arare` | 霰（日本。江戸小紋。大小の点を散らす） | 同上 | 16 の倍数で 32 px から |
| `okina` | 翁格子（日本。太い格子の中に細い格子） | 同上 | 16 の倍数 |
| `windowpane` | ウィンドウペン（ヨーロッパの織物。細い線の格子） | 同上 | 16 の倍数 |
| `glen` | グレンチェック（ヨーロッパの織物。千鳥格子と細い筋を組み合わせた綾織り） | 同上 | 48 の倍数（48 px で糸 1 本 1 ドット） |

麻の葉・鱗・亀甲・籠目・六芒星・毘沙門亀甲のベクターは本当の正三角形・正六角形で描くので、タイルは正方形ではありません（麻の葉は横 512・縦 295.6、
鱗・亀甲・籠目・六芒星は横 512・縦 443.4）。ドット絵は 30°・60° の線を 1:2・2:1 の傾きに置き換えて、正方形のタイルに描き直しています
（鱗の三角形は高さが底辺と同じ、亀甲の六角形は少し縦長）。

ケルトの組紐は、斜めの帯が交わる所で上と下を交互にくぐる、くり返して並べられる基本の形（プレイト）です。
閉じた結び目の形（ノットワーク）はまだありません。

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

## 色違いをまとめて出す（色違いのまとめ売り・デジタルペーパー）

`--colorways` か `--colorways-file` を付けると、1 つの文様を配色ごとにまとめて出します（`--out` はフォルダ。既定 `out/pattern/<文様>_colorways`）。

```bash
python -m apps.pattern seigaiha --colorways all --zip                  # 32 通り（→ out/pattern/seigaiha_colorways/ と .zip）
python -m apps.pattern asanoha --colorways wa --swap --out out/pattern/麻の葉_和の色   # 和の色 18 通り＋地と柄を入れ替えた物で 36 通り
python -m apps.pattern shippo --colorways ai,kin,ruri,navy_coral --paper 0          # 選んだ 4 通り（デジタルペーパーなし）
python -m apps.pattern all --colorways modern --out out/pattern/今風/                # 全部の文様（文様ごとのフォルダ）
python -m apps.pattern ichimatsu --colorways-file 配色.txt                          # 自分の配色（1 行 1 組で 地,柄[,名前]。// から後ろは注記）
```

配色の一覧は `retrocore/pattern/colorways.json` にあります（`python -m apps.pattern list` でも見られます）。
`wa`（和の色。藍と生成り・臙脂と生成り・桜色と紅梅など 18 組）と `modern`（今風の色。紺とコーラル・ミントと緑・セージと白など 14 組）の
2 つの組で、最初の 5 つは `--preset` と同じ色です。日本語と英語の色の名前は、出品の説明文の下書きに入ります。
地と柄の明るさが近い配色（コントラスト比 2 未満）は、作りますが警告を出します（一覧の配色はどれも 2 以上）。

できるフォルダ（中のファイルは `01_ai` のように番号と配色の名前。番号は見本の画像の番号と同じ）:

| 場所 | 中身 |
| --- | --- |
| `paper/` | デジタルペーパー。タイルを横に 4 回（`--paper-repeat`）並べた 3600 × 3600 画素（`--paper`。300 dpi で 12 インチ角。Etsy などでいちばん多い大きさ）。既定は PNG（2 色の絵なので JPG より小さく、1 枚 0.1〜0.5 MB ほど）。`--paper-format jpg` で JPG（1 枚 2〜3 MB）。`--paper 0` で作らない |
| `svg/`・`png/` | つなぎ目のないタイル（1 つの文様を `--colors` で出した物と同じ） |
| `pixel/16/`・`pixel/32/`・`pixel/48/` | ドット絵のタイル |
| `preview.png` | 全部の配色を番号付きで並べた見本（6 列。出品の 1 枚目の画像の下書き） |
| `colorways.json` | 文様の名前・意味・設定と、番号ごとの配色（地・柄・名前・コントラスト比）とファイル |
| `description.md` | まとめ売りの説明文の下書き（英語と日本語。何枚入りか・配色の一覧・元の資料） |

`--zip` で、フォルダの横に同じ名前の ZIP も作ります（日時を固定。同じ設定なら同じ ZIP）。出品のサイトには 1 つのファイルの大きさの上限があるので、
大きいときは `--colorways wa` と `modern` に分ける・`--paper 0` でタイルだけにするなどして分けてください。

麻の葉・鱗・亀甲・籠目・六芒星・毘沙門亀甲はタイルが正方形でないので、デジタルペーパーは下の端でタイルの途中で切れます（横にはつながりますが、上下に並べるとつなぎ目が出ることがあります）。

ほかのオプションと出力のファイルは [docs/cli.md](../../docs/cli.md) の「文様（Pattern App）」にあります。

## 3D 用の生地のテクスチャ（VRChat の lilToon・Unity・Blender）

`--texture 1024,2048` を付けると、正方形でつなぎ目のない色の PNG と、同じ形のノーマルマップ・ハイトマップを書き出します（`retrocore/pattern/texture.py`。CLI だけ）。

```
python -m apps.pattern seigaiha --texture 1024,2048                        # → <出力名>_tex1024_color.png・_normal.png・_height.png ほか
python -m apps.pattern seigaiha --colorways wa --texture 1024,2048 --paper 0 --pixel-sizes ""   # 色違いのまとめ（→ texture/1024/ ほか）
```

| 出力 | 中身 |
| --- | --- |
| 色（`_tex<大きさ>_color.png`・まとめでは `texture/<大きさ>/NN_キー.png`） | タイルを並べた正方形の絵。縦横の比が 1 でない文様（麻の葉・鱗など）は正方形に近くなる数だけ並べ、少し（約 1%）伸び縮みさせる |
| ノーマルマップ（`_normal.png`・`texture/<大きさ>/normal.png`） | 既定は OpenGL 形式（緑 = 上。Unity・lilToon・Blender）。`--normal-dx` で DirectX 形式。`--normal-strength` で凹凸の強さ（既定 1） |
| ハイトマップ（`_height.png`・`texture/<大きさ>/height.png`） | 灰色（白 = 高い）。柄を高く、縁をなだらかに。`--sunken` で柄を低く |
| 見本（`_tex_preview.png`・`texture_preview.png`） | 光を当てた板に貼った絵と、色・ノーマル・ハイトの 3 枚 |

形（ノーマル・ハイト）は配色によらないので、色違いのまとめでは大きさごとに 1 枚ずつです。`--texture-repeat 2` でタイルを横に 2 個以上並べます（細かい柄にしたいとき）。
lilToon では、色を「メインカラー」、ノーマルマップを「ノーマルマップ」（Unity の設定で Texture Type を Normal map に）に入れます。

### lilToon のマテリアル集（`--liltoon`）

色違いのまとめに `--liltoon` も付けると、lilToon の設定済みマテリアルを Unity の `.unitypackage` にまとめて書き出します（`retrocore/pattern/unity.py`。Unity は要りません）。

```
python -m apps.pattern seigaiha --colorways ai,sumi,shu --texture 2048 --liltoon --paper 0 --pixel-sizes ""   # → liltoon/seigaiha_liltoon.unitypackage
```

- 中身（Unity では `Assets/PatternMaterials/<文様>/` に入る。`--liltoon-folder 名前` で `PatternMaterials` を変える）:
  配色ごとのマテリアル `<文様>_NN_キー.mat`（色のテクスチャ＋ノーマルマップ）と、色替え用の `<文様>_00_recolor.mat`
  （「メインカラー」が地、「メインカラー2nd」が柄。マスクで重ねるので、2 つの色を変えるだけで好きな配色になる）、テクスチャ、README.txt
- テクスチャは `--texture` のいちばん大きい物。色は sRGB、ノーマルマップは Normal map、マスクは sRGB を切った設定で入る
- 使う側は先に lilToon（2.4.1 以降）を入れておき、unitypackage を Unity にドラッグして Import する
- 同じ文様・配色をもう一度書き出して読み込むと、同じ物として上書きされる（置き場所から GUID を決めているため）

## クロスステッチのマス目

`--stitch` を付けると、クロスステッチの図案のもとになるマス目の絵（1 画素 ＝ 1 目）も作ります。ドット絵のタイルを並べて目の数にし、円（既定）か四角で切り、外側に縁を足します。
地は既定で刺しません（布の色のまま。和柄が刺し子のように見えます）。

```bash
python -m apps.pattern seigaiha --stitch 64 --shape circle --border 2 --floss 3750,3865 --out out/pattern/青海波_刺しゅう
```

- `<出力名>_stitch.png`: 1 画素 ＝ 1 目の図（刺さない所は透明）
- `<出力名>_stitch_preview.png`: 見るための拡大した絵（1 目を 8 画素・布の色で地を塗り・10 目ごとに薄い線）
- `<出力名>_stitch.json`: 目の数・形・縁・色（糸の番号・名前・目安の色・目の数）・孤立した目（上下左右ななめに同じ色が無い 1 目）の数と場所・14・16・18 カウントの仕上がりの大きさ（cm と inch）

ブラウザ版では ② の下の「クロスステッチのマス目も作る」に同じ設定があります（タイルの大きさ・縁の色・布の色・地も刺すは「詳しく」）。オプションの全部は [docs/cli.md](../../docs/cli.md) の「クロスステッチのマス目」。

**糸の番号（DMC）**: `--floss 柄,縁` で書きます（例 `3750,3865`。縁を省くと柄と同じ）。使える番号は `retrocore/pattern/floss.json` の 48 色だけです（`python -m apps.pattern list` で一覧）。
表の番号と名前は DMC の糸の番号と色の名前で、**目安の色（hex）はこのリポジトリで画面に出すために決めた値です（DMC の公式の値ではありません）。画面の色は目安です。糸は実物の色見本で確かめてください。**
外のデータは入れていません（MIT ライセンスの 454 色のデータがありますが、元になったデータのライセンスが確かめられなかったので使っていません）。

**図案の PDF**: `--pdf` を付けると、印刷用の図案 `<出力名>_stitch.pdf` も作ります（紙は `--pdf-paper a4`（既定）か `letter`）。

```bash
python -m apps.pattern seigaiha --stitch 64 --border 2 --floss blanc --pdf --out out/pattern/青海波_刺しゅう
```

中は英語です（PDF の標準のフォントで書くので、日本語の文字は入れられません）。表紙（完成図・目の数・色の数・難しさ）、色の表と大きさ（DMC の番号・目の数・14／16／18 カウントの大きさ・布を切る大きさ・刺し方）、
色付きの図、記号の図（10 目ごとの太線・中心の矢印・番号。大きい図はページを分ける）、利用の決まりの順です。
図は画像ではなく文字と線で書くので、Pattern Keeper などの図案のアプリで読めるはずです（このリポジトリでは確かめていません）。

- **利用の決まりのページは、そのままでは仮の英文です。** 売るときは `--pdf-shop ショップ名` を付けると、その名前を入れた本番の英文になります（完成品は既定で「少量なら売ってよい」。`--pdf-finished personal` で「個人で楽しむだけ」。問い合わせ先の行は `--pdf-contact`）
- 色の見本は目安です。印刷すると画面とも違う色になります
- 「生成 AI を使わずに、伝統文様からプログラムで描いた」という一文が入ります

ブラウザ版では「クロスステッチのマス目も作る」の中の「印刷用の図案の PDF も作る」（紙の大きさは「詳しく」）。

**刺したように見える見本画像**: `--stitched` を付けると、売り場の商品画像に使う見本も作ります。マス目と同じ目の数・形・色で、
1 目ずつを布の目の上の×の糸として描き、円い木の刺しゅう枠の中に置きます。枠も布も糸もプログラムで描いていて、AI やほかの人の画像は使っていません。

```bash
python -m apps.pattern seigaiha --stitch 64 --border 2 --floss blanc,3820 --fabric "#1f3a5f" --stitched both --out out/pattern/青海波_刺しゅう
```

- `<出力名>_stitched_hoop.png`: 刺しゅう枠に入れた見本（`--stitched` か `--stitched hoop`）
- `<出力名>_stitched_plain.png`: 枠なしで図を大きくした見本（`--stitched plain`。`both` で両方）
- 大きさは一辺 2000 画素（`--stitched-size` で 600〜4000）。青海波 68 × 68 目は、枠ありで 1 目 19 画素、枠なしで 26 画素

刺した写真ではないので、売るときは説明文に「画像はデジタルの見本です」と書いてください。
ブラウザ版では「クロスステッチのマス目も作る」の中の「刺したように見える見本画像も作る」（大きさは「詳しく」）。2000 画素の絵は作るのに数秒かかります。

**配色の組の図案（12 配色の PDF と表紙）**: `--stitch-set wa12` を付けると、組の 12 通りの配色（布・柄の糸・縁の糸。`retrocore/pattern/stitch_sets.json`）で、
1 つの図案の PDF `<出力名>_set.pdf`（英語・12 配色で A4 20 ページほど）と、12 通りを四角に並べた表紙 `<出力名>_set_cover.png`（2000 × 2000 画素。売り場の 1 枚目の画像に使える）も作ります。

```bash
python -m apps.pattern seigaiha --stitch 64 --border 2 --stitch-set wa12 --out out/pattern/青海波_12配色
python -m apps.pattern asanoha --stitch 64 --border 2 --stitch-set asanoha12 --out out/pattern/麻の葉_12配色
python -m apps.pattern shippo --stitch 64 --border 2 --stitch-set shippo12 --out out/pattern/七宝_12配色
python -m apps.pattern uroko --stitch 64 --border 2 --stitch-set uroko12 --out out/pattern/鱗_12配色
python -m apps.pattern yagasuri --stitch 64 --border 2 --stitch-set yagasuri12 --out out/pattern/矢絣_12配色
```

- 組: `wa12`（和の 12 配色。青海波で作った組）と、文様ごとに選んだ組 `asanoha12`（麻の葉）・`shippo12`（七宝）・`uroko12`（鱗）・`yagasuri12`（矢絣）。
  文様ごとの組は、その文様の線の細さや塗りの多さに合わせて、布から柄がはっきり見える糸を選んでいます（布は白・生成り・黒・紺だけ、糸は DMC の 25 番）。
  七宝と鱗の組は、`--stitch-tile` を書かなければタイル 16 目で作ります（64 目に 4 回並び、形が分かりやすい）。どの組も 64 目・縁 2 目で孤立した目は 0 です。
  文様ごとの組をほかの文様に使うと、作りますが警告を出します
- PDF: 表紙（下の画像）・文様の由来（英語）・配色の表（6 通りで 1 ページ。布の色・柄と縁の DMC の番号・糸の束の数の目安）・記号の図（全部の配色に共通。X ＝ 柄・O ＝ 縁）・
  配色ごとの色の図（見て確かめる用）・大きさと用意する物と刺し方・利用の決まり（`--pdf-shop` が無ければ仮の英文）
- 表紙: 上の行ほど明るい布（白・生成り・黒と紺）、列ごとに暖かい色と寒い色を交互に、四角を隙間なくくっつけて並べます。配色の名前や番号は書きません
  （番号は左上から右へ、上の行から順で、PDF の配色の表と同じ。PDF にもそう書きます）。
  四角は、SVG と同じなめらかな文様の絵を布と糸の色で描いた物です（1 つの四角にタイルを縦横 2 回ずつ）。但し書きは書きません。刺したように見える見本は PDF の 3 ページ目です
- 布と糸の色は組で決まるので、`--floss`・`--fabric` などとは一緒に使えません。ほかの出力（`_stitch.png` など）は 1 番の配色で作ります
- ブラウザ版では「クロスステッチのマス目も作る」の中の「配色の組の図案」

**表紙の文字**: 表紙の漢字（青海波・麻の葉・七宝・鱗・矢絣）と英字は、しっぽり明朝（Shippori Mincho。FONTDASU。Copyright 2021 The Shippori Mincho Project Authors。
[SIL Open Font License 1.1](https://openfontlicense.org)。https://github.com/fontdasu/ShipporiMincho ）で描いた文字の形です。
フォントのファイルはリポジトリに入れず、`tools/make_cover_glyphs.py` で使う文字の形だけを `retrocore/pattern/cover_glyphs.json` に書き出しています
（CLI とブラウザ版で同じ画像にするため）。OFL のフォントで作った画像は、商品の画像にも使えます。ほかの文様の漢字を足すときは、
フォントを手元に用意して `python tools/make_cover_glyphs.py --font しっぽり明朝 Regular --font-kanji しっぽり明朝 Medium --kanji 漢字` で作り直します。

## 名前・意味・元の資料

文様ごとの名前・読み・英語の名前・意味（日本語と英語。2〜3 文）・元の資料・自分で決めた所（`design_note`）は
`retrocore/pattern/catalog.json` にあり、出力の JSON と説明文の下書き（`<出力名>_description.md`）に入ります。
元の資料はまだ具体的な資料を選んでいないので `checked: false` にしてあり、下書きにも「（要確認）」と出ます。
出品の前に、参考にした資料（The Grammar of Ornament・メトロポリタン美術館の Open Access・NDL イメージバンクなど）を
1 つずつ選んで書いてください（NDL イメージバンクは出典と「加工した」旨の記載が要ります）。

使う文様は権利の問題が少ない物だけにします（古代ギリシャ・ケルト（古代と中世初期）・イスラム幾何学・日本の一般的な和柄・ヨーロッパの織物の組織と編み物の柄）。
卍の形がつながる文様（紗綾形など）は、海外の店で誤解されやすいので入れません。
アイヌ・サーミ・メキシコの先住民の意匠など、使うと問題になる物は入れません（テストが `region` を確かめます）。
