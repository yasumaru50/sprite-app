# まとめたシートの JSON（"animations" 入り）から SpriteFrames を作って再生する（Godot 4 用）。
# apps/sprite/README.md の「まとめたシートの JSON から SpriteFrames を作る例」に、動きの切り替えを足したもの。
extends AnimatedSprite2D

@export_file("*.json") var sheet_json := "res://sprites/hero_anims_22x28_8f.json"

var _names: Array = []
var _k := 0  # 今の動きの番号


func _ready() -> void:
	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(sheet_json))
	var tex: Texture2D = load(sheet_json.get_base_dir().path_join(data["image"]))  # PNG は JSON と同じフォルダ
	var sf := SpriteFrames.new()
	for anim_name in data["animations"]:
		var a: Dictionary = data["animations"][anim_name]
		var base_ms := float(a["duration_ms"])  # その動きでいちばん多い時間
		if not sf.has_animation(anim_name):
			sf.add_animation(anim_name)
		sf.set_animation_speed(anim_name, 1000.0 / base_ms)  # FPS
		sf.set_animation_loop(anim_name, a["loop"])  # false は最後のコマで止まる
		for i in a["frames"]:  # シート全体での通し番号（frames[] の index）
			var f: Dictionary = data["frames"][int(i)]
			var atlas := AtlasTexture.new()
			atlas.atlas = tex
			atlas.region = Rect2(f["x"], f["y"], f["width"], f["height"])
			sf.add_frame(anim_name, atlas, float(f["duration_ms"]) / base_ms)  # コマごとの長さ（倍率）
	if not data["animations"].has("default"):
		sf.remove_animation("default")  # SpriteFrames.new() に最初からある空の動き
	sprite_frames = sf
	centered = false
	offset = Vector2(-floor(float(data["pivot"]["x"])), -floor(float(data.get("ground_y", data["pivot"]["y"]))))  # 足元をノードの位置に
	_names = data["animations"].keys()
	play(_names[_k])  # 最初の動き（idle）を再生
	print("動き: ", animation)


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("ui_accept"):  # スペース・Enter で次の動きに
		_k = (_k + 1) % _names.size()
		play(_names[_k])
		print("動き: ", animation)
