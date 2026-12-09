use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5::qwen3_5_layer_layout::Qwen3_5LayerLayout;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5::qwen3_5_mlp::Qwen3_5Mlp;
use mist_model_architecture_qwen3_5::qwen3_5_mlp_projection_formats::Qwen3_5MlpProjectionFormats;
use mist_model_architecture_qwen3_5::qwen3_5_rotary_position_embedding::Qwen3_5RotaryPositionEmbedding;
use mist_model_architecture_qwen3_5::qwen3_5_swiglu_mlp::Qwen3_5SwigluMlp;
use mist_model_variant_qwen3_5_0_8b::qwen3_5_0_8b::Qwen3_5_0_8b;
use mist_transformer_decoder_tensor_inventory::projection_format::ProjectionFormat;

use crate::tiny_qwen3_5_vision_encoder::tiny_qwen3_5_vision_encoder;

#[must_use]
pub fn tiny_qwen3_5_architecture() -> Qwen3_5Architecture {
    let published = Qwen3_5_0_8b::default().architecture;

    Qwen3_5Architecture {
        hidden_size: 8,
        mlp: Qwen3_5Mlp::Swiglu(Qwen3_5SwigluMlp {
            intermediate_size: 16,
            formats: Qwen3_5MlpProjectionFormats::Uniform(ProjectionFormat::Unquantized),
        }),
        embedding_rows: 32,
        layer_layout: Qwen3_5LayerLayout {
            layer_count: 4,
            ..published.layer_layout
        },
        full_attention: Qwen3_5FullAttention {
            query_heads: 2,
            key_value_heads: 1,
            head_dimension: 4,
            rotary_position_embedding: Qwen3_5RotaryPositionEmbedding {
                rotated_dimensions_per_head: 2,
                ..published.full_attention.rotary_position_embedding
            },
        },
        linear_attention: Qwen3_5LinearAttention {
            query_key_heads: 1,
            value_heads: 2,
            query_key_head_dimension: 4,
            value_head_dimension: 4,
            ..published.linear_attention
        },
        checkpoint_layout: Qwen3_5CheckpointLayout::ConditionalGeneration {
            vision_encoder: tiny_qwen3_5_vision_encoder(),
            multi_token_prediction: Qwen3_5_0_8b::multi_token_prediction(),
            ignored_tensor_dtype: published.checkpoint_weight_dtypes.projections,
        },
        ..published
    }
}
