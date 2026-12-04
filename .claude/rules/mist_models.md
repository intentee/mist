---
kind: spec
---

# Models

- mist serves only the models in its model catalogue.
- mist declares every dimension of a model's architecture itself; no configuration file is read.
- A model's checkpoint is the exact set of files mist declares by path, read either from the Hugging Face repository commit mist pins or from a local directory, and verified before use.
- Every tensor of a checkpoint is consumed or explicitly ignored, with the expected element format and shape.
- Architectures are Qwen3.5 dense, Qwen3.5 mixture of experts and Qwen3; Qwen3.8 models use the Qwen3.5 dense architecture.
- Weights are BF16, FP8 with one scale per output channel, or NVFP4 in 16-element blocks; activations and the KV cache are quantized exactly as the checkpoint declares.
- Every served model fits on one supported device with room for at least one request of its served context.
- Input is text only; vision and multi-token-prediction tensors are ignored.
