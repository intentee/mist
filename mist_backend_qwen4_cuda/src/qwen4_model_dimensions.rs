use std::num::NonZeroU32;

use mist_qwen4_checkpoint_schema::constants::ACTIVE_EXPERT_COUNT;
use mist_qwen4_checkpoint_schema::constants::END_OF_TEXT_TOKEN_ID;
use mist_qwen4_checkpoint_schema::constants::FULL_ATTENTION_HEAD_DIM;
use mist_qwen4_checkpoint_schema::constants::FULL_ATTENTION_KEY_VALUE_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::FULL_ATTENTION_QUERY_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::FULL_ATTENTION_ROTARY_DIM;
use mist_qwen4_checkpoint_schema::constants::HIDDEN_SIZE;
use mist_qwen4_checkpoint_schema::constants::HYPER_CONNECTION_LOW_RANK;
use mist_qwen4_checkpoint_schema::constants::HYPER_CONNECTION_STREAM_COUNT;
use mist_qwen4_checkpoint_schema::constants::INDEXER_BUDGET_TOKENS;
use mist_qwen4_checkpoint_schema::constants::INDEXER_COMPRESS_RATIO;
use mist_qwen4_checkpoint_schema::constants::INDEXER_HEAD_DIM;
use mist_qwen4_checkpoint_schema::constants::INDEXER_QUERY_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::LAYER_COUNT;
use mist_qwen4_checkpoint_schema::constants::LINEAR_ATTENTION_CONV_KERNEL_SIZE;
use mist_qwen4_checkpoint_schema::constants::LINEAR_ATTENTION_KEY_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::LINEAR_ATTENTION_KEY_HEAD_DIM;
use mist_qwen4_checkpoint_schema::constants::LINEAR_ATTENTION_VALUE_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::LINEAR_ATTENTION_VALUE_HEAD_DIM;
use mist_qwen4_checkpoint_schema::constants::PLE_CONV_DILATION;
use mist_qwen4_checkpoint_schema::constants::PLE_CONV_KERNEL_SIZE;
use mist_qwen4_checkpoint_schema::constants::PLE_EMBEDDING_DIM;
use mist_qwen4_checkpoint_schema::constants::PLE_LAYER_INDEX;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_HEAD_COUNT;
use mist_qwen4_checkpoint_schema::constants::PLE_NGRAM_SHARD_COUNT;
use mist_qwen4_checkpoint_schema::constants::RMS_NORM_EPSILON;
use mist_qwen4_checkpoint_schema::constants::ROUTED_EXPERT_COUNT;
use mist_qwen4_checkpoint_schema::constants::ROUTED_EXPERT_INTERMEDIATE_SIZE;
use mist_qwen4_checkpoint_schema::constants::SHARED_EXPERT_INTERMEDIATE_SIZE;
use mist_qwen4_checkpoint_schema::constants::VOCABULARY_SIZE;
use mist_qwen4_checkpoint_schema::qwen4_layer_kind::Qwen4LayerKind;

use crate::lm_head_slice_range::LmHeadSliceRange;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

/// Structural dimensions of a Qwen4 hybrid GDN/QSA mixture-of-experts model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ModelDimensions {
    pub hidden_size: NonZeroU32,
    pub layer_count: NonZeroU32,
    pub vocabulary_size: NonZeroU32,
    pub eos_token_id: u32,
    pub rms_norm_epsilon: f32,
    pub hyper_connection_stream_count: NonZeroU32,
    pub hyper_connection_low_rank: NonZeroU32,
    pub linear_attention_key_head_count: NonZeroU32,
    pub linear_attention_key_head_dim: NonZeroU32,
    pub linear_attention_value_head_count: NonZeroU32,
    pub linear_attention_value_head_dim: NonZeroU32,
    pub linear_attention_conv_kernel_size: NonZeroU32,
    pub full_attention_query_head_count: NonZeroU32,
    pub full_attention_kv_head_count: NonZeroU32,
    pub full_attention_head_dim: NonZeroU32,
    pub full_attention_rotary_dim: NonZeroU32,
    pub rope_theta: f32,
    pub indexer_query_head_count: NonZeroU32,
    pub indexer_head_dim: NonZeroU32,
    pub indexer_compress_ratio: NonZeroU32,
    pub indexer_key_block_budget: NonZeroU32,
    pub routed_expert_count: NonZeroU32,
    pub active_expert_count: NonZeroU32,
    pub routed_expert_intermediate_size: NonZeroU32,
    pub shared_expert_intermediate_size: NonZeroU32,
    pub ple_layer_index: u32,
    pub ple_embedding_dim: NonZeroU32,
    pub ple_conv_kernel_size: NonZeroU32,
    pub ple_conv_dilation: NonZeroU32,
    pub ple_shard_count: NonZeroU32,
}

impl Qwen4ModelDimensions {
    /// Returns the canonical 40-layer Qwen4-35B-A3B model geometry.
    #[must_use]
    pub const fn qwen4_35b_a3b() -> Self {
        Self {
            hidden_size: NonZeroU32::MIN.saturating_add(HIDDEN_SIZE - 1),
            layer_count: NonZeroU32::MIN.saturating_add(LAYER_COUNT - 1),
            vocabulary_size: NonZeroU32::MIN.saturating_add(VOCABULARY_SIZE - 1),
            eos_token_id: END_OF_TEXT_TOKEN_ID,
            rms_norm_epsilon: RMS_NORM_EPSILON,
            hyper_connection_stream_count: NonZeroU32::MIN
                .saturating_add(HYPER_CONNECTION_STREAM_COUNT - 1),
            hyper_connection_low_rank: NonZeroU32::MIN
                .saturating_add(HYPER_CONNECTION_LOW_RANK - 1),
            linear_attention_key_head_count: NonZeroU32::MIN
                .saturating_add(LINEAR_ATTENTION_KEY_HEAD_COUNT - 1),
            linear_attention_key_head_dim: NonZeroU32::MIN
                .saturating_add(LINEAR_ATTENTION_KEY_HEAD_DIM - 1),
            linear_attention_value_head_count: NonZeroU32::MIN
                .saturating_add(LINEAR_ATTENTION_VALUE_HEAD_COUNT - 1),
            linear_attention_value_head_dim: NonZeroU32::MIN
                .saturating_add(LINEAR_ATTENTION_VALUE_HEAD_DIM - 1),
            linear_attention_conv_kernel_size: NonZeroU32::MIN
                .saturating_add(LINEAR_ATTENTION_CONV_KERNEL_SIZE - 1),
            full_attention_query_head_count: NonZeroU32::MIN
                .saturating_add(FULL_ATTENTION_QUERY_HEAD_COUNT - 1),
            full_attention_kv_head_count: NonZeroU32::MIN
                .saturating_add(FULL_ATTENTION_KEY_VALUE_HEAD_COUNT - 1),
            full_attention_head_dim: NonZeroU32::MIN.saturating_add(FULL_ATTENTION_HEAD_DIM - 1),
            full_attention_rotary_dim: NonZeroU32::MIN
                .saturating_add(FULL_ATTENTION_ROTARY_DIM - 1),
            rope_theta: 10_000_000.0_f32,
            indexer_query_head_count: NonZeroU32::MIN.saturating_add(INDEXER_QUERY_HEAD_COUNT - 1),
            indexer_head_dim: NonZeroU32::MIN.saturating_add(INDEXER_HEAD_DIM - 1),
            indexer_compress_ratio: NonZeroU32::MIN.saturating_add(INDEXER_COMPRESS_RATIO - 1),
            indexer_key_block_budget: NonZeroU32::MIN
                .saturating_add((INDEXER_BUDGET_TOKENS / INDEXER_COMPRESS_RATIO) - 1),
            routed_expert_count: NonZeroU32::MIN.saturating_add(ROUTED_EXPERT_COUNT - 1),
            active_expert_count: NonZeroU32::MIN.saturating_add(ACTIVE_EXPERT_COUNT - 1),
            routed_expert_intermediate_size: NonZeroU32::MIN
                .saturating_add(ROUTED_EXPERT_INTERMEDIATE_SIZE - 1),
            shared_expert_intermediate_size: NonZeroU32::MIN
                .saturating_add(SHARED_EXPERT_INTERMEDIATE_SIZE - 1),
            ple_layer_index: PLE_LAYER_INDEX,
            ple_embedding_dim: NonZeroU32::MIN.saturating_add(PLE_EMBEDDING_DIM - 1),
            ple_conv_kernel_size: NonZeroU32::MIN.saturating_add(PLE_CONV_KERNEL_SIZE - 1),
            ple_conv_dilation: NonZeroU32::MIN.saturating_add(PLE_CONV_DILATION - 1),
            ple_shard_count: NonZeroU32::MIN.saturating_add(PLE_NGRAM_SHARD_COUNT - 1),
        }
    }

    /// Maximum decompressed BF16 staging buffer size required by any single `DFloat11`-compressed
    /// static matrix or `lm_head` slice under these dimensions.
    #[must_use]
    pub fn dfloat11_staging_byte_count(&self) -> usize {
        let hidden = self.hidden_size.get() as usize;
        let gdn_in_rows = self
            .gdn_qkv_width()
            .saturating_add(self.gdn_value_width())
            .saturating_add(
                self.linear_attention_value_head_count
                    .get()
                    .saturating_mul(2),
            ) as usize;
        let gdn_out_cols = self.gdn_value_width() as usize;
        let qsa_in_rows = self
            .qsa_query_width()
            .saturating_mul(2)
            .saturating_add(self.qsa_kv_width().saturating_mul(2))
            .saturating_add(self.qsa_indexer_qk_width()) as usize;
        let qsa_out_cols = self.qsa_query_width() as usize;
        let moe_in_rows = self
            .routed_expert_count
            .get()
            .saturating_add(self.shared_expert_intermediate_size.get().saturating_mul(2))
            as usize;
        let shared_inter = self.shared_expert_intermediate_size.get() as usize;
        let ple_kv_rows = self.hyper_width().saturating_add(self.hidden_size.get()) as usize;
        let ple_dim = self.ple_embedding_dim.get() as usize;
        let max_lm_head_rows =
            LmHeadSliceRange::split_vocabulary(self.vocabulary_size, self.hidden_size)
                .into_iter()
                .map(
                    |LmHeadSliceRange {
                         vocabulary_count, ..
                     }| vocabulary_count.get() as usize,
                )
                .max()
                .unwrap_or(1);

        let max_elements = [
            gdn_in_rows.saturating_mul(hidden),
            hidden.saturating_mul(gdn_out_cols),
            qsa_in_rows.saturating_mul(hidden),
            hidden.saturating_mul(qsa_out_cols),
            moe_in_rows.saturating_mul(hidden),
            hidden.saturating_mul(shared_inter),
            ple_kv_rows.saturating_mul(ple_dim),
            max_lm_head_rows.saturating_mul(hidden),
        ]
        .into_iter()
        .max()
        .unwrap_or(1);
        max_elements
            .saturating_mul(size_of::<u16>())
            .div_ceil(256)
            .saturating_mul(256)
    }

    /// Exact byte size of the BF16 token embedding table (`vocabulary_size * hidden_size * 2`).
    #[must_use]
    pub const fn embed_tokens_byte_count(&self) -> u64 {
        (self.vocabulary_size.get() as u64)
            .saturating_mul(self.hidden_size.get() as u64)
            .saturating_mul(size_of::<u16>() as u64)
    }

    /// Returns the total GDN key projection width across all key heads.
    #[must_use]
    pub const fn gdn_key_width(&self) -> u32 {
        self.linear_attention_key_head_count
            .get()
            .saturating_mul(self.linear_attention_key_head_dim.get())
    }

    /// Returns the concatenated GDN query, key, and value projection width.
    #[must_use]
    pub const fn gdn_qkv_width(&self) -> u32 {
        self.gdn_key_width()
            .saturating_mul(2)
            .saturating_add(self.gdn_value_width())
    }

    /// Returns the total GDN value projection width across all value heads.
    #[must_use]
    pub const fn gdn_value_width(&self) -> u32 {
        self.linear_attention_value_head_count
            .get()
            .saturating_mul(self.linear_attention_value_head_dim.get())
    }

    /// Returns the flattened hyper-connection width (`hidden_size * stream_count`).
    #[must_use]
    pub const fn hyper_width(&self) -> u32 {
        self.hidden_size
            .get()
            .saturating_mul(self.hyper_connection_stream_count.get())
    }

    /// Returns the PLE dilated convolution history length in tokens.
    #[must_use]
    pub const fn ple_conv_state_length(&self) -> u32 {
        self.ple_conv_kernel_size
            .get()
            .saturating_sub(1)
            .saturating_mul(self.ple_conv_dilation.get())
    }

    /// Returns the per-head width of each of the 16 PLE n-gram heads.
    #[must_use]
    pub const fn ple_ngram_head_dim(&self) -> u32 {
        self.ple_embedding_dim.get().saturating_div(16)
    }

    /// Returns the packed QSA sparse indexer query-and-key projection width.
    #[must_use]
    pub const fn qsa_indexer_qk_width(&self) -> u32 {
        self.indexer_query_head_count
            .get()
            .saturating_add(1)
            .saturating_mul(self.indexer_head_dim.get())
    }

    /// Returns the total QSA key/value projection width across KV heads.
    #[must_use]
    pub const fn qsa_kv_width(&self) -> u32 {
        self.full_attention_kv_head_count
            .get()
            .saturating_mul(self.full_attention_head_dim.get())
    }

    /// Returns the total QSA query projection width across query heads.
    #[must_use]
    pub const fn qsa_query_width(&self) -> u32 {
        self.full_attention_query_head_count
            .get()
            .saturating_mul(self.full_attention_head_dim.get())
    }

    pub(crate) const fn gdn_layer_count(&self) -> u32 {
        let mut count = 0_u32;
        let mut index = 0_u32;
        while index < self.layer_count.get() {
            if matches!(
                Qwen4LayerKind::at_layer_index(index as usize),
                Qwen4LayerKind::LinearAttention
            ) {
                count = count.saturating_add(1);
            }
            index = index.saturating_add(1);
        }
        count
    }

    pub(crate) const fn qsa_layer_count(&self) -> u32 {
        self.layer_count
            .get()
            .saturating_sub(self.gdn_layer_count())
    }

    pub(crate) fn validate(&self) -> Result<(), Qwen4CudaBackendError> {
        let ple_heads = u32::try_from(PLE_NGRAM_HEAD_COUNT).unwrap_or(16);
        let valid = self.rms_norm_epsilon.is_finite()
            && self.rms_norm_epsilon > 0.0
            && self.rope_theta.is_finite()
            && self.rope_theta > 0.0
            && self.eos_token_id < self.vocabulary_size.get()
            && self.ple_layer_index < self.layer_count.get()
            && self.ple_embedding_dim.get().is_multiple_of(ple_heads)
            && self.ple_conv_kernel_size.get() >= 2
            && self.linear_attention_conv_kernel_size.get() >= 2
            && self
                .linear_attention_value_head_count
                .get()
                .is_multiple_of(self.linear_attention_key_head_count.get())
            && self
                .full_attention_query_head_count
                .get()
                .is_multiple_of(self.full_attention_kv_head_count.get())
            && self.full_attention_rotary_dim.get() <= self.full_attention_head_dim.get()
            && self.full_attention_rotary_dim.get() <= self.indexer_head_dim.get()
            && self.full_attention_rotary_dim.get().is_multiple_of(2)
            && self.indexer_compress_ratio.get() >= 2
            && self.active_expert_count.get() <= self.routed_expert_count.get()
            && self.gdn_layer_count() > 0
            && self.qsa_layer_count() > 0;

        valid
            .then_some(())
            .ok_or(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "model dimensions violate Qwen4 layer or kernel invariants",
            })
    }
}
