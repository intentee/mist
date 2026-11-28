---
kind: spec
---

# Capacity

- Capacity is a deterministic function of the model, the device and the backend; the user configures none of it.
- The device budget minus weights, workspace and graph pool becomes whole KV pages of the backend's page size; a request's KV cache and its recurrent state both occupy whole pages.
- A model's served context is its declared context when one request of it fits in the pages, otherwise the longest context that fits.
- A budget whose pages cannot hold one page-long request with its recurrent state is rejected before the engine starts.
- A request is admitted only when its worst case, prompt plus maximum output, and its recurrent state fit in free pages, and one of the backend's batch rows is free.
- An admitted request always completes; nothing is preempted or evicted.
- Requests that do not fit wait in a first-in-first-out queue that holds at most one device's worth of worst-case reservations, in pages and batch rows; a request that does not fit in it is rejected as over capacity.
- The capacity plan, including the served context, and the live occupancy are exported.
