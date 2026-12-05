use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_attention::Qwen3Attention;
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[test]
fn query_heads_that_do_not_group_evenly_have_no_decoder_layout() {
    let architecture = tiny_qwen3_architecture();

    assert!(
        Qwen3Architecture {
            attention: Qwen3Attention {
                query_heads: 3,
                key_value_heads: 2,
                ..architecture.attention
            },
            ..architecture
        }
        .checked_decoder_layout_and_tensor_schemas()
        .is_none()
    );
}
