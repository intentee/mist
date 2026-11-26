use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;

#[test]
fn text_model_checkpoint_ignores_no_tensor() {
    assert!(
        Qwen3_5Architecture {
            checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
            ..tiny_qwen3_5_architecture()
        }
        .checked_ignored_tensor_schema()
        .unwrap()
        .entries
        .is_empty()
    );
}
