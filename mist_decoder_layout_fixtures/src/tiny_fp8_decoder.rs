use std::num::NonZeroU32;

use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::synthetic_decoder_mlp::SyntheticDecoderMlp;
use crate::synthetic_decoder_spec::SyntheticDecoderSpec;
use crate::tiny_hybrid_decoder::tiny_hybrid_decoder;

#[must_use]
pub const fn tiny_fp8_decoder() -> SyntheticDecoderSpec {
    SyntheticDecoderSpec {
        hidden_size: NonZeroU32::MIN.saturating_add(127),
        query_heads: NonZeroU32::MIN.saturating_add(3),
        key_value_heads: NonZeroU32::MIN.saturating_add(1),
        head_dimension: NonZeroU32::MIN.saturating_add(31),
        rotated_dimensions_per_head: NonZeroU32::MIN.saturating_add(7),
        linear_query_key_heads: NonZeroU32::MIN.saturating_add(1),
        linear_value_heads: NonZeroU32::MIN.saturating_add(3),
        linear_query_key_head_dimension: NonZeroU32::MIN.saturating_add(31),
        linear_value_head_dimension: NonZeroU32::MIN.saturating_add(31),
        attention_projection_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
        linear_projection_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
        mlp: SyntheticDecoderMlp::Swiglu {
            intermediate_size: NonZeroU32::MIN.saturating_add(255),
            gate_and_up_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
            down_format: ProjectionFormat::Fp8E4m3PerOutputChannel,
        },
        kv_cache_dtype: SafetensorsDtype::F8E4m3,
        ..tiny_hybrid_decoder()
    }
}
