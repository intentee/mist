use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture_error::Qwen3_5ArchitectureError;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_transformer_decoder_tensor_inventory::decoder_layout_error::DecoderLayoutError;

#[test]
fn linear_attention_value_heads_that_do_not_group_evenly_are_rejected() {
    let architecture = tiny_qwen3_5_architecture();

    assert!(matches!(
        Qwen3_5Architecture {
            linear_attention: Qwen3_5LinearAttention {
                query_key_heads: 2,
                value_heads: 3,
                ..architecture.linear_attention
            },
            ..architecture
        }
        .decoder_layout_and_tensor_schemas(),
        Err(Qwen3_5ArchitectureError::DecoderLayoutInvalid(
            DecoderLayoutError::ValueHeadsNotGroupedEvenly {
            value_head_count,
            query_key_head_count,
            }
        )) if [value_head_count.get(), query_key_head_count.get()] == [3, 2]
    ));
}
