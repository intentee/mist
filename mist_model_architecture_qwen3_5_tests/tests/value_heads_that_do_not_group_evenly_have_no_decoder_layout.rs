use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_linear_attention::Qwen3_5LinearAttention;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn value_heads_that_do_not_group_evenly_have_no_decoder_layout() {
    let architecture = tiny_qwen3_5_architecture();

    assert!(
        Qwen3_5Architecture {
            linear_attention: Qwen3_5LinearAttention {
                query_key_heads: 2,
                value_heads: 3,
                ..architecture.linear_attention
            },
            ..architecture
        }
        .checked_decoder_layout_and_tensor_schemas()
        .is_none()
    );
}
