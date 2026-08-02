"""
LoadExternalNoise - A general-purpose ComfyUI custom node that loads an
externally generated initial noise tensor (safetensors) as-is and uses it
as the "noise" input for SamplerCustomAdvanced.

If you want to use initial noise generated in another environment
(e.g. a torch.Generator on a different torch device, or a different RNG
implementation) as-is, write that noise out as a safetensors file
(storing a float32 tensor of shape (batch, channels, frames, latent_h,
latent_w) under the key "noise"). This node loads it and passes it to
SamplerCustomAdvanced as a NOISE type.
"""
import os

import torch
import folder_paths
from safetensors.torch import load_file


class Noise_LoadExternal:
    def __init__(self, file_path, seed=0):
        self.file_path = file_path
        self.seed = seed  # To satisfy the NOISE type contract (SamplerCustomAdvanced references noise.seed). For display purposes only.

    def generate_noise(self, input_latent):
        latent_image = input_latent["samples"]

        sd = load_file(self.file_path)
        if "noise" not in sd:
            raise ValueError(f"Key 'noise' not found in '{self.file_path}'.")
        noise = sd["noise"]

        if tuple(noise.shape) != tuple(latent_image.shape):
            raise ValueError(
                f"The loaded noise shape {tuple(noise.shape)} does not match the latent_image shape {tuple(latent_image.shape)}."
                f" Check that the noise file's generation conditions (width/height/channels, etc.) match latent_image."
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
    DESCRIPTION = "Loads externally generated initial noise (safetensors) and passes it to SamplerCustomAdvanced in place of RandomNoise. Connect a NoiseVariation node afterward if you want to apply a slight perturbation."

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
