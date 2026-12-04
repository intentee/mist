---
kind: spec
---

# Decision models

- mist serves the decision families OpenJev, Kev, Clef and Decision-2.0, each as its authors publish it, or quantized by `mist quantize` from the weights its authors publish.
- A decision request holds a state and questions; each question is a choice, a score or a yes-or-no question with its options.
- A decision returns, for every option, a finite score and a probability; the probabilities of a question sum to 1.
- OpenJev scores options by the logits of their single-token labels at the last prompt token.
- Kev scores options by its pointer head: the query of the last token against the key of each option's end marker.
- Clef scores every question of one prompt jointly with its joint head.
- Decision-2.0 scores options with its bilinear head over the marked option and question spans.
- Temperatures and score biases come from the checkpoint; a question type with no declared temperature is rejected.
- Checkpoint files are read as data; nothing they contain is executed.
- Decision requests are batched across requests and share their common prompt prefix.
