---
kind: spec
---

# Determinism

- A request's output depends only on its input, the model and its seed: bit for bit, whatever else is batched with it.
- Sampling other than greedy requires an explicit seed.
- The same request on the same model and hardware gives the same output across restarts.
- A non-finite logit or score fails only its own request.
