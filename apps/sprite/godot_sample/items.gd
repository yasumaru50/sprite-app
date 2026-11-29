# 素材ごとに別の PNG（_items.json）を読んで、地面の線（このノードの位置）に左から並べる（Godot 4 用）。
extends Node2D

@export_file("*.json") var items_json := "res://sprites/props_items.json"
@export var gap := 4  # 素材の間のすき間（ドット）


func _ready() -> void:
	var data: Dictionary = JSON.parse_string(FileAccess.get_file_as_string(items_json))
	var x := 0
	for it in data["items"]:
		var s := Sprite2D.new()
		s.name = it["name"]
		s.texture = load(items_json.get_base_dir().path_join(it["image"]))  # PNG は JSON と同じフォルダ
		s.centered = false
		var px := floorf(float(it["pivot"]["x"]))  # 半ドットは先に切り捨てる
		s.offset = Vector2(-px, -float(it["ground_y"]))  # 足元の真ん中をノードの位置に
		s.position = Vector2(x + px, 0)
		add_child(s)
		x += int(it["width"]) + gap
