---
kind: spec
---

# Scheduling

- Every step fills its token budget with decode, prefill and decision rows whenever work is waiting.
- Prefill is split only at positions fixed by the request itself, never by what else is batched.
- Requests are served in arrival order.
- Common prompt prefixes are computed once and shared.
