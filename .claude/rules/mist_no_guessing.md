---
kind: rule
---

# No guessing

- Every decision in the code follows from declared input: typed fields, token ids, the declared formats of files, a model's published files, a device's reported properties, or a spec.
- Nothing is guessed, defaulted or inferred from names, text, shapes, positions or counts; a value the input does not declare is an error.
- When several candidates could apply, the input declares which one; nothing picks the first, the lowest or the only one found.
- Every constant states its source: a model's published files, a device or CUDA document, a pinned tool, or a spec.
- Every result is deterministic: the same input gives the same output, bit for bit.
- Any ambiguity is an error that names what is ambiguous.
