/// Canonical served model identifier for Qwen4-35B-A3B NVFP4.
pub const SERVED_MODEL_ID: &str = "qwen4-35b-a3b";

/// Pinned Hugging Face repository owner for the mixed-precision NVFP4 serving checkpoint.
pub const NVFP4_REPOSITORY_OWNER: &str = "RadixArk";

/// Pinned Hugging Face repository name for the mixed-precision NVFP4 serving checkpoint.
pub const NVFP4_REPOSITORY_NAME: &str = "Qwen4-35B-A3B-NVFP4";

/// Pinned Hugging Face commit SHA for `RadixArk/Qwen4-35B-A3B-NVFP4`.
pub const NVFP4_COMMIT_SHA: &str = "b5e5f103d0413640b83981af5b9cb932fd0e6d53";

/// Pinned Hugging Face repository owner for the official BF16 reference checkpoint.
pub const BF16_REFERENCE_REPOSITORY_OWNER: &str = "Qwen";

/// Pinned Hugging Face repository name for the official BF16 reference checkpoint.
pub const BF16_REFERENCE_REPOSITORY_NAME: &str = "Qwen4-35B-A3B";

/// Pinned Hugging Face commit SHA for `Qwen/Qwen4-35B-A3B`.
pub const BF16_REFERENCE_COMMIT_SHA: &str = "c93e56b88723044caa5fb44d752795e41f7a0cc8";

/// Relative path of the Hugging Face-compatible tokenizer JSON inside Qwen4 checkpoints.
pub const TOKENIZER_PATH_IN_CHECKPOINT: &str = "tokenizer-compat/tokenizer.json";

/// Model hidden dimension.
pub const HIDDEN_SIZE: u32 = 2_048;

/// Total transformer decoder layers (10 groups of 3 linear attention + 1 sparse full attention).
pub const LAYER_COUNT: u32 = 40;

/// Vocabulary and embedding row count.
pub const VOCABULARY_SIZE: u32 = 248_320;

/// Maximum context length declared by Qwen4-35B-A3B.
pub const MAX_CONTEXT_TOKENS: u64 = 1_048_576;

/// `RMSNorm` epsilon.
pub const RMS_NORM_EPSILON: f32 = 1e-6;

/// Beginning-of-sequence and primary end-of-sequence token ID (`<|endoftext|>`).
pub const END_OF_TEXT_TOKEN_ID: u32 = 248_044;

/// Chat turn end token ID (`<|im_end|>`).
pub const IM_END_TOKEN_ID: u32 = 248_046;

/// Number of parallel residual streams in Hyper-Connections.
pub const HYPER_CONNECTION_STREAM_COUNT: u32 = 4;

/// Low-rank bottleneck width in Hyper-Connections.
pub const HYPER_CONNECTION_LOW_RANK: u32 = 256;

/// Gated delta-net key/query head count.
pub const LINEAR_ATTENTION_KEY_HEAD_COUNT: u32 = 16;

/// Gated delta-net key/query head dimension.
pub const LINEAR_ATTENTION_KEY_HEAD_DIM: u32 = 128;

/// Gated delta-net value head count.
pub const LINEAR_ATTENTION_VALUE_HEAD_COUNT: u32 = 32;

/// Gated delta-net value head dimension.
pub const LINEAR_ATTENTION_VALUE_HEAD_DIM: u32 = 128;

/// Gated delta-net causal depthwise convolution kernel width.
pub const LINEAR_ATTENTION_CONV_KERNEL_SIZE: u32 = 4;

/// Sparse full-attention query head count.
pub const FULL_ATTENTION_QUERY_HEAD_COUNT: u32 = 16;

/// Sparse full-attention key/value head count.
pub const FULL_ATTENTION_KEY_VALUE_HEAD_COUNT: u32 = 2;

/// Sparse full-attention head dimension.
pub const FULL_ATTENTION_HEAD_DIM: u32 = 256;

/// Rotated dimensions per full-attention head (`partial_rotary_factor = 0.25`).
pub const FULL_ATTENTION_ROTARY_DIM: u32 = 64;

/// Rotary position embedding base frequency (`rope_theta`).
pub const ROPE_THETA: f64 = 10_000_000.0;

/// Qwen Sparse Attention indexer query head count.
pub const INDEXER_QUERY_HEAD_COUNT: u32 = 4;

/// Qwen Sparse Attention indexer key head count.
pub const INDEXER_KEY_HEAD_COUNT: u32 = 1;

/// Qwen Sparse Attention indexer head dimension.
pub const INDEXER_HEAD_DIM: u32 = 128;

/// Qwen Sparse Attention micro-block compression ratio (4 tokens per index key).
pub const INDEXER_COMPRESS_RATIO: u32 = 4;

/// Qwen Sparse Attention active token budget (top 512 micro-blocks + causal tail).
pub const INDEXER_BUDGET_TOKENS: u32 = 2_048;

/// Routed experts per mixture-of-experts layer.
pub const ROUTED_EXPERT_COUNT: u32 = 256;

/// Routed experts activated per token.
pub const ACTIVE_EXPERT_COUNT: u32 = 8;

/// Intermediate width of each routed expert MLP.
pub const ROUTED_EXPERT_INTERMEDIATE_SIZE: u32 = 512;

/// Intermediate width of the shared expert MLP.
pub const SHARED_EXPERT_INTERMEDIATE_SIZE: u32 = 512;

/// Zero-indexed decoder layer carrying the Per-Layer Embedding (PLE) n-gram module.
pub const PLE_LAYER_INDEX: u32 = 1;

/// Maximum n-gram order for PLE (bigrams and trigrams).
pub const PLE_MAX_NGRAM_ORDER: u32 = 3;

/// Hash heads per n-gram order (8 bigram + 8 trigram = 16 lookups per token).
pub const PLE_NGRAM_HEADS_PER_ORDER: u32 = 8;

/// Base prime table size for PLE n-gram hashing.
pub const PLE_NGRAM_VOCAB_BASE: u64 = 10_000_000;

/// Number of FP8 E4M3 shards storing the PLE n-gram table.
pub const PLE_NGRAM_SHARD_COUNT: u32 = 128;

/// Embedding width of each PLE n-gram lookup row.
pub const PLE_EMBEDDING_DIM: u32 = 2_048;

/// Causal convolution kernel width inside the PLE module.
pub const PLE_CONV_KERNEL_SIZE: u32 = 4;

/// Causal convolution dilation inside the PLE module (`dilation = ngram_size`).
pub const PLE_CONV_DILATION: u32 = 3;

/// Per-sequence causal convolution history length inside the PLE module (`(4 - 1) * 3 = 9`).
pub const PLE_CONV_STATE_LENGTH: u32 = 9;

/// Total PLE n-gram lookup heads per token (`(ngram_size - 1) * heads_per_ngram = 16`).
pub const PLE_NGRAM_HEAD_COUNT: usize = 16;

/// Width of each individual PLE n-gram head row (`ple_embed_dim / 16 = 128`).
pub const PLE_NGRAM_HEAD_DIM: u32 = 128;

/// Rows stored in each of the 128 PLE n-gram table shards (`160_003_584 / 128`).
pub const PLE_NGRAM_ROWS_PER_SHARD: u64 = 1_250_028;

/// Total rows across all 128 PLE n-gram table shards (padded to a multiple of 512).
pub const PLE_NGRAM_TOTAL_ROWS: u64 = 160_003_584;

/// Canonical SplitMix64-derived n-gram token hash multipliers stored in the Qwen4-35B-A3B checkpoint.
pub const PLE_NGRAM_TOKEN_MULTIPLIERS: [i64; 3] =
    [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071];

/// Canonical per-head base row offsets in the Qwen4-35B-A3B PLE n-gram table.
pub const PLE_NGRAM_HEAD_OFFSETS: [i64; 16] = [
    0,
    10_000_019,
    20_000_098,
    30_000_201,
    40_000_322,
    50_000_461,
    60_000_602,
    70_000_771,
    80_000_960,
    90_001_183,
    100_001_412,
    110_001_659,
    120_001_912,
    130_002_173,
    140_002_444,
    150_002_747,
];

/// Canonical prime table sizes for the 16 Qwen4-35B-A3B PLE n-gram hash heads.
pub const PLE_NGRAM_HEAD_VOCAB_SIZES: [i64; 16] = [
    10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169, 10_000_189,
    10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271, 10_000_303, 10_000_339,
];

/// Vision encoder transformer block depth ignored by text-only serving.
pub const VISION_BLOCK_COUNT: u32 = 27;

/// Vision encoder hidden width ignored by text-only serving.
pub const VISION_HIDDEN_SIZE: u64 = 1_152;

/// Vision encoder MLP intermediate width ignored by text-only serving.
pub const VISION_INTERMEDIATE_SIZE: u64 = 4_304;

/// Vision encoder position embedding row count ignored by text-only serving.
pub const VISION_POSITION_EMBEDDING_COUNT: u64 = 2_304;

/// NVFP4 block quantization group size.
pub const NVFP4_GROUP_SIZE: u32 = 16;

/// Safetensors shard paths in `RadixArk/Qwen4-35B-A3B-NVFP4`.
pub const NVFP4_SHARD_PATHS: [&str; 11] = [
    "model-00001-of-00011.safetensors",
    "model-00002-of-00011.safetensors",
    "model-00003-of-00011.safetensors",
    "model-00004-of-00011.safetensors",
    "model-00005-of-00011.safetensors",
    "model-00006-of-00011.safetensors",
    "model-00007-of-00011.safetensors",
    "model-00008-of-00011.safetensors",
    "model-00009-of-00011.safetensors",
    "model-00010-of-00011.safetensors",
    "model-00011-of-00011.safetensors",
];

/// Safetensors shard paths in `Qwen/Qwen4-35B-A3B`.
pub const BF16_REFERENCE_SHARD_PATHS: [&str; 33] = [
    "model-00001-of-00033.safetensors",
    "model-00002-of-00033.safetensors",
    "model-00003-of-00033.safetensors",
    "model-00004-of-00033.safetensors",
    "model-00005-of-00033.safetensors",
    "model-00006-of-00033.safetensors",
    "model-00007-of-00033.safetensors",
    "model-00008-of-00033.safetensors",
    "model-00009-of-00033.safetensors",
    "model-00010-of-00033.safetensors",
    "model-00011-of-00033.safetensors",
    "model-00012-of-00033.safetensors",
    "model-00013-of-00033.safetensors",
    "model-00014-of-00033.safetensors",
    "model-00015-of-00033.safetensors",
    "model-00016-of-00033.safetensors",
    "model-00017-of-00033.safetensors",
    "model-00018-of-00033.safetensors",
    "model-00019-of-00033.safetensors",
    "model-00020-of-00033.safetensors",
    "model-00021-of-00033.safetensors",
    "model-00022-of-00033.safetensors",
    "model-00023-of-00033.safetensors",
    "model-00024-of-00033.safetensors",
    "model-00025-of-00033.safetensors",
    "model-00026-of-00033.safetensors",
    "model-00027-of-00033.safetensors",
    "model-00028-of-00033.safetensors",
    "model-00029-of-00033.safetensors",
    "model-00030-of-00033.safetensors",
    "model-00031-of-00033.safetensors",
    "model-00032-of-00033.safetensors",
    "model-00033-of-00033.safetensors",
];
