use std::num::NonZeroU32;

/// Architecture dimensions of a Qwen4 decoder checkpoint for exact `f64` reference evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ReferenceDimensions {
    pub vocabulary_size: NonZeroU32,
    pub hidden_size: NonZeroU32,
    pub layer_count: NonZeroU32,
    pub full_attention_interval: NonZeroU32,
    pub hyper_connection_stream_count: NonZeroU32,
    pub hyper_connection_lowrank: NonZeroU32,
    pub linear_attention_key_head_count: NonZeroU32,
    pub linear_attention_value_head_count: NonZeroU32,
    pub linear_attention_key_head_dim: NonZeroU32,
    pub linear_attention_value_head_dim: NonZeroU32,
    pub linear_attention_conv_kernel_size: NonZeroU32,
    pub qsa_query_head_count: NonZeroU32,
    pub qsa_kv_head_count: NonZeroU32,
    pub qsa_head_dim: NonZeroU32,
    pub qsa_rotary_dim: NonZeroU32,
    pub qsa_indexer_head_count: NonZeroU32,
    pub qsa_indexer_head_dim: NonZeroU32,
    pub qsa_indexer_compress_ratio: NonZeroU32,
    pub qsa_indexer_budget_tokens: NonZeroU32,
    pub rope_theta: f64,
    pub routed_expert_count: NonZeroU32,
    pub experts_per_token: NonZeroU32,
    pub moe_intermediate_size: NonZeroU32,
    pub shared_expert_intermediate_size: NonZeroU32,
    pub ple_layer_index: u32,
    pub ple_embed_dim: NonZeroU32,
    pub ple_conv_kernel_size: NonZeroU32,
    pub ple_conv_dilation: NonZeroU32,
    pub ple_shard_count: NonZeroU32,
    pub eos_token_id: u32,
    pub rms_norm_epsilon: f64,
}

impl Qwen4ReferenceDimensions {
    #[must_use]
    pub const fn hyper_width(&self) -> usize {
        (self.hyper_connection_stream_count.get() as usize)
            .saturating_mul(self.hidden_size.get() as usize)
    }

    #[must_use]
    pub const fn is_qsa_layer(&self, layer_index: u32) -> bool {
        let interval = self.full_attention_interval.get();

        matches!(
            layer_index.checked_rem(interval),
            Some(rem) if rem == interval.saturating_sub(1)
        )
    }

    #[must_use]
    pub const fn qsa_top_k_groups(&self) -> usize {
        match self
            .qsa_indexer_budget_tokens
            .get()
            .checked_div(self.qsa_indexer_compress_ratio.get())
        {
            Some(groups) => groups as usize,
            None => 0,
        }
    }
}
