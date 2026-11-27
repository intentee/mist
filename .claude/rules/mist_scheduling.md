---
kind: spec
---

# Scheduling

- Every step fills its token budget with decode, prefill and decision rows whenever work is waiting.
- Prefill is split only at absolute positions that are multiples of the backend's KV page size.
- Requests are served in arrival order.
- Common prompt prefixes are computed once and shared.
