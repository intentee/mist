use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn text_model_checkpoint_ignores_no_tensor() {
    assert!(
        Qwen3_5Architecture {
            checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
            ..tiny_qwen3_5_architecture()
        }
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas
        .ignored
        .entries
        .is_empty()
    );
}
