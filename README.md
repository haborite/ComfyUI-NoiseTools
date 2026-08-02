# custom_nodes/

このディレクトリの中身をそのまま `ComfyUI/custom_nodes/` にコピーする。

- `load_external_noise.py` (`LoadExternalNoise`) — 外部で生成されたノイズテンソル(safetensors)を読み込みNOISE型として渡す
- `noise_variation.py` (`NoiseVariation`) — NOISE出力に別seedのノイズを少しだけ混ぜて微修正するフィルタ

