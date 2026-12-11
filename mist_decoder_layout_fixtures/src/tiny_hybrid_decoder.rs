use std::num::NonZeroU32;

use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::synthetic_decoder_mlp::SyntheticDecoderMlp;
use crate::synthetic_decoder_spec::SyntheticDecoderSpec;

#[must_use]
pub const fn tiny_hybrid_decoder() -> SyntheticDecoderSpec {
    SyntheticDecoderSpec {
        embedding_rows: NonZeroU32::MIN.saturating_add(31),
        hidden_size: NonZeroU32::MIN.saturating_add(7),
        layer_count: NonZeroU32::MIN.saturating_add(3),
        full_attention_only: false,
        query_heads: NonZeroU32::MIN.saturating_add(1),
        key_value_heads: NonZeroU32::MIN,
        head_dimension: NonZeroU32::MIN.saturating_add(3),
        rotated_dimensions_per_head: NonZeroU32::MIN.saturating_add(1),
        linear_query_key_heads: NonZeroU32::MIN,
        linear_value_heads: NonZeroU32::MIN.saturating_add(1),
        linear_query_key_head_dimension: NonZeroU32::MIN.saturating_add(3),
        linear_value_head_dimension: NonZeroU32::MIN.saturating_add(3),
        linear_convolution_kernel_size: NonZeroU32::MIN.saturating_add(3),
        attention_projection_format: ProjectionFormat::Unquantized,
        linear_projection_format: ProjectionFormat::Unquantized,
        linear_beta_decay_format: ProjectionFormat::Unquantized,
        mlp: SyntheticDecoderMlp::Swiglu {
            intermediate_size: NonZeroU32::MIN.saturating_add(15),
            gate_and_up_format: ProjectionFormat::Unquantized,
            down_format: ProjectionFormat::Unquantized,
        },
        tied_lm_head: true,
        kv_cache_dtype: SafetensorsDtype::Bf16,
        include_ignored_tensor: true,
    }
}
