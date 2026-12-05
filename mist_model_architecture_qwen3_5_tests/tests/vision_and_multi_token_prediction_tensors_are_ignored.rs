use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn vision_and_multi_token_prediction_tensors_are_ignored() {
    let ignored_schema = tiny_qwen3_5_architecture()
        .checked_decoder_layout_and_tensor_schemas()
        .unwrap()
        .tensor_schemas
        .ignored;
    let ignored_shape = |name: &str| {
        ignored_schema
            .entries
            .iter()
            .find(
                |TensorSchemaEntry {
                     name: entry_name, ..
                 }| entry_name == name,
            )
            .map(|TensorSchemaEntry { shape, .. }| shape.clone())
    };

    assert_eq!(
        [
            "model.visual.blocks.0.attn.qkv.weight",
            "mtp.fc.weight",
            "model.language_model.norm.weight",
        ]
        .map(ignored_shape),
        [Some(vec![12, 4]), Some(vec![8, 16]), None]
    );
}
