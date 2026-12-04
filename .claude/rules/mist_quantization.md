---
kind: spec
---

# Quantization

- `mist quantize` writes a catalogued model's checkpoint from its pinned source weights and its pinned calibration data.
- The written checkpoint is a deterministic function of those inputs: bit for bit.
- Weights are quantized by GPTQ into the formats of the models spec; static activation and KV-cache scales come from the calibration data.
- The source model need not fit in device or host memory: it is quantized one decoder layer at a time.
- A checkpoint is written completely or not at all; a failed run leaves nothing behind.
