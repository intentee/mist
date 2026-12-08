use std::collections::BTreeMap;
use std::collections::BTreeSet;

use tempfile::TempDir;

use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;
use mist_weight_upload_encodings_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encodings_tests::written_tensor::WrittenTensor;

#[test]
fn delta_rule_decay_rates_are_the_exponentials_of_a_log_in_f64() {
    let directory = TempDir::new().unwrap();
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new("a_log".to_owned(), vec![2], &F32Dtype),
            bytes: F32Dtype.encode_from_f32(&[0.0, -0.5]),
        }],
    )
    .unwrap();

    assert_eq!(
        WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::DeltaRuleDecayRates {
                    a_log_tensor_name: "a_log".to_owned(),
                },
                16,
                &checkpoint,
                &mut BTreeMap::new(),
            )
            .unwrap(),
        [1.0_f64, (-0.5_f64).exp()]
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect::<Vec<u8>>()
    );
}
