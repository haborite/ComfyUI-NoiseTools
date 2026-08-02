"""
NoiseVariation - 既存のNOISE(RandomNoiseやLoadExternalNoiseの出力)を受け取り、
そこに別のseedのガウスノイズを少しだけ混ぜて微修正する、汎用ComfyUIカスタム
ノード。

blend方式:
  new_noise = base_noise * sqrt(1 - strength^2) + variation_noise * strength
(各要素の分散を1に保つ球面補間に近い混合)。strengthが小さいほどベースの
構図を保ったまま微修正になり、1に近いほど別のノイズに近づく。
variation_strengthは手動で固定値を入力するFLOATウィジェット。
"""
import torch


def _blend_variation(noise, variation_strength, variation_seed):
    """base noiseにvariation_seed由来のガウスノイズを球面補間的に混ぜる。variation_strength<=0なら何もしない。"""
    if variation_strength <= 0.0:
        return noise

    generator = torch.manual_seed(variation_seed)
    variation_noise = torch.randn(noise.shape, generator=generator, dtype=torch.float32, device="cpu")
    strength = min(1.0, variation_strength)
    blended = noise.to(torch.float32) * ((1.0 - strength ** 2) ** 0.5) + variation_noise * strength
    return blended.to(dtype=noise.dtype)


class Noise_Variation:
    def __init__(self, base_noise, variation_strength=0.0, variation_seed=0):
        self.base_noise = base_noise
        self.variation_strength = variation_strength  # 0.0-1.0
        self.variation_seed = variation_seed
        self.seed = getattr(base_noise, "seed", variation_seed)  # NOISE型の契約。ベース側のseedをそのまま引き継ぐ

    def generate_noise(self, input_latent):
        noise = self.base_noise.generate_noise(input_latent)
        return _blend_variation(noise, self.variation_strength, self.variation_seed)


class NoiseVariation:
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "noise": ("NOISE",),
            },
            "optional": {
                "variation_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "0なら入力されたnoiseをそのまま素通しする。大きいほどvariation_seed側のノイズに近づく微修正。手動で固定値を入力する。"}),
                "variation_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "微修正に使うノイズのseed。入力側(RandomNoise等)のseedを固定した状態でこちらをrandomize/incrementすると、構図を保ったまま少しずつ違うバリエーションが得られる。"}),
            },
        }

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "apply"
    CATEGORY = "noise"
    DESCRIPTION = "RandomNoiseやLoadExternalNoiseの出力(NOISE)に、別seedのノイズを少しだけ混ぜて微修正するフィルタノード。variation_strength=0なら入力をそのまま通す。"

    def apply(self, noise, variation_strength=0.0, variation_seed=0):
        return (Noise_Variation(noise, variation_strength, variation_seed),)


NODE_CLASS_MAPPINGS = {
    "NoiseVariation": NoiseVariation,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NoiseVariation": "Noise Variation",
}
