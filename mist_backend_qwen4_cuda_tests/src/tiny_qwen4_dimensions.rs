use std::num::NonZeroU32;

use mist_backend_qwen4_cuda::qwen4_model_dimensions::Qwen4ModelDimensions;

/// Tiny 4-layer Qwen4 geometry (3 GDN + 1 QSA, PLE on layer 1) compatible with both BF16 and NVFP4 kernels.
#[must_use]
pub const fn tiny_qwen4_dimensions() -> Qwen4ModelDimensions {
    Qwen4ModelDimensions {
        hidden_size: NonZeroU32::MIN.saturating_add(63),
        layer_count: NonZeroU32::MIN.saturating_add(3),
        vocabulary_size: NonZeroU32::MIN.saturating_add(63),
        eos_token_id: 0,
        rms_norm_epsilon: 1e-6,
        hyper_connection_stream_count: NonZeroU32::MIN.saturating_add(3),
        hyper_connection_low_rank: NonZeroU32::MIN.saturating_add(15),
        linear_attention_key_head_count: NonZeroU32::MIN.saturating_add(1),
        linear_attention_key_head_dim: NonZeroU32::MIN.saturating_add(15),
        linear_attention_value_head_count: NonZeroU32::MIN.saturating_add(3),
        linear_attention_value_head_dim: NonZeroU32::MIN.saturating_add(15),
        linear_attention_conv_kernel_size: NonZeroU32::MIN.saturating_add(3),
        full_attention_query_head_count: NonZeroU32::MIN.saturating_add(1),
        full_attention_kv_head_count: NonZeroU32::MIN,
        full_attention_head_dim: NonZeroU32::MIN.saturating_add(31),
        full_attention_rotary_dim: NonZeroU32::MIN.saturating_add(7),
        rope_theta: 10_000.0_f32,
        indexer_query_head_count: NonZeroU32::MIN.saturating_add(1),
        indexer_head_dim: NonZeroU32::MIN.saturating_add(15),
        indexer_compress_ratio: NonZeroU32::MIN.saturating_add(3),
        indexer_key_block_budget: NonZeroU32::MIN.saturating_add(3),
        routed_expert_count: NonZeroU32::MIN.saturating_add(3),
        active_expert_count: NonZeroU32::MIN.saturating_add(1),
        routed_expert_intermediate_size: NonZeroU32::MIN.saturating_add(63),
        shared_expert_intermediate_size: NonZeroU32::MIN.saturating_add(31),
        ple_layer_index: 1,
        ple_embedding_dim: NonZeroU32::MIN.saturating_add(63),
        ple_conv_kernel_size: NonZeroU32::MIN.saturating_add(3),
        ple_conv_dilation: NonZeroU32::MIN.saturating_add(2),
        ple_shard_count: NonZeroU32::MIN.saturating_add(1),
    }
}
