use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_full_attention::Qwen3_5FullAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;

#[test]
fn query_heads_that_do_not_group_evenly_are_rejected() {
    let architecture = tiny_qwen3_5_architecture();

    assert!(matches!(
        Qwen3_5Architecture {
            full_attention: Qwen3_5FullAttention {
                query_heads: 3,
                key_value_heads: 2,
                ..architecture.full_attention
            },
            ..architecture
        }
        .decoder_layout_and_tensor_schemas(),
        Err(Qwen3_5ArchitectureError::DecoderLayoutInvalid(
            DecoderLayoutError::QueryHeadsNotGroupedEvenly {
            query_head_count,
            key_value_head_count,
            }
        )) if [query_head_count.get(), key_value_head_count.get()] == [3, 2]
    ));
}
