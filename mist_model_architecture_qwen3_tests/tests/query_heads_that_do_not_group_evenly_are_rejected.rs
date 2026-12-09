use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_architecture_error::Qwen3ArchitectureError;
use mist_model_architecture_qwen3::qwen3_attention::Qwen3Attention;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;

#[test]
fn query_heads_that_do_not_group_evenly_are_rejected() {
    let architecture = tiny_qwen3_architecture();

    assert!(matches!(
        Qwen3Architecture {
            attention: Qwen3Attention {
                query_heads: 3,
                key_value_heads: 2,
                ..architecture.attention
            },
            ..architecture
        }
        .decoder_layout_and_tensor_schemas(),
        Err(Qwen3ArchitectureError::DecoderLayoutInvalid(
            DecoderLayoutError::QueryHeadsNotGroupedEvenly {
            query_head_count,
            key_value_head_count,
            }
        )) if [query_head_count.get(), key_value_head_count.get()] == [3, 2]
    ));
}
