# Contributing

Thanks for checking out Mist.

We don't accept external code pull requests. In the age of LLMs, reviewing external code thoroughly just isn't realistic for us, and we build Mist using our own internal tooling and workflow that we aren't ready to share publicly yet.

If you'd like to help, opening a GitHub Issue with any of the following is genuinely appreciated:

- **Use-cases:** Real workloads you're trying to run, latency/throughput goals, decision-serving scenarios, or NixOS deployment needs.
- **Benchmarks:** Reproducible comparisons (throughput, TTFT/ITL, mixed completion + decision load, or accuracy/calibration) against other engines or baselines.
- **Hardware:** Access, sponsorship, or test reports on GPUs other than RTX 5090 (e.g. RTX PRO 4500/5000/6000 Blackwell) so we can verify and add support for them.
- **Tests:** Minimal repros for bugs, tricky edge cases (tokenization, grammars, prefix caching, calibration, order invariance), or evaluation suites and datasets.

For bugs or benchmarks, please include your GPU/driver version, checkpoint revision, and the request or parameters needed to reproduce what you saw.
