---
kind: spec
---

# API

- mist serves a native HTTP API for generation, decisions, capacity, occupancy, health and metrics.
- mist serves OpenAI-compatible completions and chat completions, with streaming and log probabilities.
- Completions accept prompts as token ids.
- The API is versioned; a breaking change is a new version.
- Health reports ready only after the model is loaded and warmed up.
