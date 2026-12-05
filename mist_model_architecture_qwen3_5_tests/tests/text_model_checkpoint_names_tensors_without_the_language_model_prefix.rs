use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_checkpoint_layout::Qwen3_5CheckpointLayout;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn text_model_checkpoint_names_tensors_without_the_language_model_prefix() {
    assert_eq!(
        Qwen3_5Architecture {
            checkpoint_layout: Qwen3_5CheckpointLayout::TextModel,
            ..tiny_qwen3_5_architecture()
        }
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas
        .consumed
        .entries
        .iter()
        .take(2)
        .map(|TensorSchemaEntry { name, .. }| name.as_str())
        .collect::<Vec<&str>>(),
        ["embed_tokens.weight", "layers.0.input_layernorm.weight"]
    );
}
