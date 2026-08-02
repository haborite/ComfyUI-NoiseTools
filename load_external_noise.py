"""
LoadExternalNoise - 外部で生成された初期ノイズテンソル(safetensors)を
そのまま読み込んでSamplerCustomAdvancedの"noise"入力として使うための
汎用ComfyUIカスタムノード。

他の環境(別のtorchデバイス上のtorch.Generatorや、別のRNG実装)で生成した
初期ノイズをそのまま使いたい場合、そのノイズをsafetensorsファイル
(キー"noise"に(batch, channels, frames, latent_h, latent_w)形状の
float32テンソルを格納したもの)として書き出しておけば、このノードで
読み込んでNOISE型としてSamplerCustomAdvancedへ渡せる。
"""
import os

import torch
import folder_paths
from safetensors.torch import load_file


class Noise_LoadExternal:
    def __init__(self, file_path, seed=0):
        self.file_path = file_path
        self.seed = seed  # NOISE型の契約(SamplerCustomAdvancedがnoise.seedを参照する)を満たすため。参考表示用。

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]

        sd = load_file(self.file_path)
        if "noise" not in sd:
            raise ValueError(f"'{self.file_path}' に 'noise' キーが見つかりません。")
        noise = sd["noise"]

        if tuple(noise.shape) != tuple(latent_image.shape):
            raise ValueError(
                f"読み込んだノイズの形状 {tuple(noise.shape)} が latent_image の形状 {tuple(latent_image.shape)} と一致しません。"
                f" ノイズファイルの生成条件(width/height/channels等)がlatent_imageと一致しているか確認してください。"
            )

        return noise.to(dtype=latent_image.dtype, device="cpu")


class LoadExternalNoise:
    @classmethod
    def INPUT_TYPES(cls):
        noise_dir = os.path.join(folder_paths.get_input_directory(), "noise")

        files = []
        if os.path.isdir(noise_dir):
            files = sorted(
                f for f in os.listdir(noise_dir)
                if f.endswith(".safetensors")
            )

        return {
            "required": {
                "file_path": (files,),
            },
        }

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "get_noise"
    CATEGORY = "noise"
    DESCRIPTION = "外部で生成した初期ノイズ(safetensors)を読み込み、RandomNoiseの代わりにSamplerCustomAdvancedへ渡す。微修正を加えたい場合はNoiseVariationノードを後段に繋ぐ。"

    def get_noise(self, file_path):
        resolved_path = os.path.join(
            folder_paths.get_input_directory(),
            "noise",
            file_path,
        )

        return (Noise_LoadExternal(resolved_path),)


NODE_CLASS_MAPPINGS = {
    "LoadExternalNoise": LoadExternalNoise,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadExternalNoise": "Load External Noise",
}
