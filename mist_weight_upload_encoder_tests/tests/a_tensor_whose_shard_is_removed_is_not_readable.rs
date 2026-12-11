use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;

use tempfile::TempDir;

use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;
use mist_weight_upload_encoder_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encoder_tests::written_tensor::WrittenTensor;

#[test]
fn a_tensor_whose_shard_is_removed_is_not_readable() {
    let directory = TempDir::new().unwrap();
    let shard_path = directory.path().join("model.safetensors");
    let checkpoint = written_checkpoint(
        &shard_path,
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new("a_log".to_owned(), vec![2], &F32Dtype),
            bytes: F32Dtype.encode_from_f32(&[0.0, -0.5]),
        }],
    )
    .unwrap();

    fs::OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&shard_path)
        .unwrap();

    assert!(matches!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::DeltaRuleDecayRates {
                    a_log_tensor_name: "a_log".to_owned(),
                },
                16,
                &checkpoint,
                &mut BTreeMap::new(),
            ),
        Err(WeightUploadEncoderError::WeightTensorNotReadable(
            SafetensorsCheckpointError::TensorUnreadable { name, .. }
        )) if name == "a_log"
    ));
}
