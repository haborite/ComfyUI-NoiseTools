# NoiseTools

Copy the contents of this directory as-is into `ComfyUI/custom_nodes/`.

- `load_external_noise.py` (`LoadExternalNoise`) — loads an externally generated noise tensor (safetensors) and passes it as a NOISE type
- `noise_variation.py` (`NoiseVariation`) — a filter that slightly perturbs a NOISE output by blending in noise from a different seed
