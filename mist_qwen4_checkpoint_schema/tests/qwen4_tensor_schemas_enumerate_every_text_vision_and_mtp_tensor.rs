use std::collections::BTreeSet;

use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

#[test]
fn qwen4_tensor_schemas_enumerate_every_text_vision_and_mtp_tensor() {
    let nvfp4 = Qwen4CheckpointPrecision::Nvfp4Mixed.tensor_schemas();
    let bf16 = Qwen4CheckpointPrecision::Bf16Reference.tensor_schemas();

    assert_eq!(nvfp4.consumed.entries.len(), 123_903);
    assert_eq!(nvfp4.ignored.entries.len(), 364);
    assert_eq!(bf16.consumed.entries.len(), 1_102);
    assert_eq!(bf16.ignored.entries.len(), 364);

    let nvfp4_unique: BTreeSet<&str> = nvfp4
        .consumed
        .entries
        .iter()
        .chain(nvfp4.ignored.entries.iter())
        .map(|TensorSchemaEntry { name, .. }| name.as_str())
        .collect();
    assert_eq!(nvfp4_unique.len(), 124_267);

    let bf16_unique: BTreeSet<&str> = bf16
        .consumed
        .entries
        .iter()
        .chain(bf16.ignored.entries.iter())
        .map(|TensorSchemaEntry { name, .. }| name.as_str())
        .collect();
    assert_eq!(bf16_unique.len(), 1_466);
}
