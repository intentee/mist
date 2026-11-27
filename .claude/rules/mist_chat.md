---
kind: spec
---

# Chat and tool calls

- Chat messages render to ChatML tokens natively; no template engine runs.
- Message text is rendered verbatim; text that encodes to any added token of the vocabulary is rejected.
- Thinking is on or off per request; Qwen3.8 additionally takes a reasoning effort.
- Streamed output is split into reasoning, content and tool calls by special-token ids.
- A request's tools are declared once each; a duplicate name or a schema that does not compile is rejected.
- A tool call is generated under a grammar built from its tool's schema and is validated against that schema again before it is returned.
- A stream cut by the token limit ends with a finish reason saying so.
