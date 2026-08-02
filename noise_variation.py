"""
NoiseVariation - A general-purpose ComfyUI custom node that takes an
existing NOISE (the output of RandomNoise, LoadExternalNoise, etc.) and
slightly perturbs it by blending in Gaussian noise from a different seed.

Blend method:
  new_noise = base_noise * sqrt(1 - strength^2) + variation_noise * strength
(a mix close to spherical interpolation that keeps the variance of each
element at 1). The smaller strength is, the more the perturbation
preserves the base composition; the closer to 1, the closer it gets to
an entirely different noise. variation_strength is a FLOAT widget for
manually entering a fixed value.
"""
import torch


def _blend_variation(noise, variation_strength, variation_seed):
    """Blends Gaussian noise derived from variation_seed into the base noise via spherical interpolation. Does nothing if variation_strength<=0."""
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
        self.seed = getattr(base_noise, "seed", variation_seed)  # NOISE type contract. Carries over the base side's seed as-is.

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
                "variation_strength": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01, "tooltip": "If 0, the input noise passes through unchanged. The larger it is, the more the perturbation approaches the variation_seed noise. Enter a fixed value manually."}),
                "variation_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "control_after_generate": True, "tooltip": "The seed for the noise used in the perturbation. Fixing the input side's seed (e.g. RandomNoise) and randomizing/incrementing this one yields slightly different variations while preserving the composition."}),
            },
        }

    RETURN_TYPES = ("NOISE",)
    FUNCTION = "apply"
    CATEGORY = "noise"
    DESCRIPTION = "A filter node that slightly perturbs a NOISE output (from RandomNoise, LoadExternalNoise, etc.) by blending in noise from a different seed. If variation_strength=0, the input passes through unchanged."

    def apply(self, noise, variation_strength=0.0, variation_seed=0):
        return (Noise_Variation(noise, variation_strength, variation_seed),)


NODE_CLASS_MAPPINGS = {
    "NoiseVariation": NoiseVariation,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "NoiseVariation": "Noise Variation",
}
