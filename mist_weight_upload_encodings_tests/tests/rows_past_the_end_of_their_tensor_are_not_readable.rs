use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU32;

use tempfile::TempDir;

use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;
use mist_weight_upload_encodings::weight_upload_encodings_error::WeightUploadEncodingsError;
use mist_weight_upload_encodings_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encodings_tests::written_tensor::WrittenTensor;

#[test]
fn rows_past_the_end_of_their_tensor_are_not_readable() {
    let directory = TempDir::new().unwrap();
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new("w".to_owned(), vec![3, 2], &F32Dtype),
            bytes: F32Dtype.encode_from_f32(&[0.0; 6]),
        }],
    )
    .unwrap();

    assert!(matches!(
        WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::TensorRows {
                    tensor_name: "w".to_owned(),
                    row_width: NonZeroU32::new(2).unwrap(),
                    row_ranges: vec![RowRange {
                        first_row: 3,
                        row_count: 1,
                    }],
                    device_format: DeviceWeightFormat::F32,
                },
                8,
                &checkpoint,
                &mut BTreeMap::new(),
            ),
        Err(WeightUploadEncodingsError::WeightTensorNotReadable(
            SafetensorsCheckpointError::TensorByteRangeOutsideTensor {
                offset: 24,
                length: 8,
                ..
            }
        ))
    ));
}
