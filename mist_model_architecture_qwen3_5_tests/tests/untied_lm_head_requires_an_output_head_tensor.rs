use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn untied_lm_head_requires_an_output_head_tensor() {
    let entries = Qwen3_5Architecture {
        lm_head: Qwen3_5LmHead::Untied,
        ..tiny_qwen3_5_architecture()
    }
    .checked_decoder_layout_and_tensor_schemas()
    .unwrap()
    .tensor_schemas
    .consumed
    .entries;
    let output_head = entries.last().unwrap();

    assert_eq!(
        (output_head.name.as_str(), output_head.shape.as_slice()),
        ("lm_head.weight", [32, 8].as_slice())
    );
}
