use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;

use tempfile::TempDir;

use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;
use mist_weight_upload_encoder_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encoder_tests::written_tensor::WrittenTensor;

#[test]
fn an_encoding_of_tensors_that_differ_between_checkpoints_reads_them_again() {
    let directory = TempDir::new().unwrap();
    let shard_path = directory.path().join("model.safetensors");
    let checkpoint = written_checkpoint(
        &shard_path,
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new("a_log".to_owned(), vec![1], &F32Dtype),
            bytes: F32Dtype.encode_from_f32(&[0.0]),
        }],
    )
    .unwrap();
    let source = WeightUploadSource::DeltaRuleDecayRates {
        a_log_tensor_name: "a_log".to_owned(),
    };
    let mut encodings =
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new());

    encodings
        .encoded(&source, 8, &checkpoint, &mut BTreeMap::new())
        .unwrap();
    fs::OpenOptions::new()
        .write(true)
        .truncate(true)
        .open(&shard_path)
        .unwrap();

    assert!(matches!(
        encodings.encoded(&source, 8, &checkpoint, &mut BTreeMap::new()),
        Err(WeightUploadEncoderError::WeightTensorNotReadable(_))
    ));
}
