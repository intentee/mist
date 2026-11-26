---
kind: spec
---

# Grammars

- A generation request may carry one grammar: Lark, JSON Schema or regular expression.
- Every sampled token keeps the output a prefix of a sentence of the grammar.
- Output generated under a JSON Schema is validated against it before it is returned.
- A request with both a grammar and tools is rejected.
