/// The context of the tiny quantization target: 16 KV pages of 64 tokens, enough for a tiny calibration request's shared prefix, its longest row and the KV pages that hold the recurrent state its rows fork from.
pub const TINY_QUANTIZATION_MAX_CONTEXT_TOKENS: u64 = 1024;

/// The device memory the tiny quantization runs in: its activation store, statistics, GPTQ workspace and each single layer's weights take under a mebibyte, so one gibibyte leaves every single layer over a hundred thousand of the tiny model's eight-kibibyte KV pages, which bounds the engine's page bookkeeping that the whole device budget would make take seconds per single layer.
pub const TINY_QUANTIZATION_MEMORY_BUDGET_BYTES: u64 = 1 << 30;
