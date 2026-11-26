---
kind: spec
---

# Stability

- All device memory is reserved at startup; serving allocates none.
- The engine refuses to start on an unsupported GPU or driver.
- Shutdown finishes or rejects every request in flight before the process exits.
- One node serves one model; scaling is horizontal, driven by exported capacity and occupancy.
