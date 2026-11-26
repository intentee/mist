---
kind: spec
---

# Strictness

- Every input is parsed strictly: an unknown field, a missing field or an unsupported value is an error.
- Any ambiguity is an error that names what is ambiguous; nothing is guessed and nothing falls back.
- A setting given in two places with two values is rejected.
- An OpenAI-compatible parameter that mist does not implement is rejected, never ignored.
- Every error is typed and carries what is needed to correct the input.
