use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_dimension::DecoderLayoutDimension;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;

#[test]
fn zero_query_heads_are_rejected_naming_the_query_heads() {
    let tiny = tiny_qwen3_5_architecture();

    assert!(matches!(
        Qwen3_5Architecture {
            full_attention: Qwen3_5FullAttention {
                query_heads: 0,
                ..tiny.full_attention
            },
            ..tiny
        }
        .decoder_layout_and_tensor_schemas(),
        Err(Qwen3_5ArchitectureError::DecoderLayoutInvalid(
            DecoderLayoutError::DimensionZero {
                dimension: DecoderLayoutDimension::QueryHeads
            }
        ))
    ));
}
