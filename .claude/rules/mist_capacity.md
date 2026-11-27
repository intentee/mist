---
kind: spec
---

# Capacity

- Capacity is a deterministic function of the model, the device and the backend; the user configures none of it.
- The device budget minus weights, workspace and graph pool holds one state slot per batch row of the backend; the rest becomes whole KV pages of the backend's page size.
- A budget that cannot hold the fixed costs, the state slots, or one request of the model's full context is rejected before the engine starts.
- A request is admitted only when its worst case, prompt plus maximum output, fits in free pages and a free state slot.
- An admitted request always completes; nothing is preempted or evicted.
- Requests that do not fit wait in a first-in-first-out queue that holds at most one device's worth of worst-case reservations, in KV pages and state slots; a request that does not fit in it is rejected as over capacity.
- The capacity plan and the live occupancy are exported.
