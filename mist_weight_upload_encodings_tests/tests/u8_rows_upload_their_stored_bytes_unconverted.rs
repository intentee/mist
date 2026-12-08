use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU32;

use tempfile::TempDir;

use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_u8::u8_dtype::U8Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;
use mist_weight_upload_encodings_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encodings_tests::written_tensor::WrittenTensor;

#[test]
fn u8_rows_upload_their_stored_bytes_unconverted() {
    let directory = TempDir::new().unwrap();
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new("w".to_owned(), vec![3, 2], &U8Dtype),
            bytes: U8Dtype.encode_from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        }],
    )
    .unwrap();

    assert_eq!(
        WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::TensorRows {
                    tensor_name: "w".to_owned(),
                    row_width: NonZeroU32::new(2).unwrap(),
                    row_ranges: vec![RowRange {
                        first_row: 1,
                        row_count: 2,
                    }],
                    device_format: DeviceWeightFormat::StoredBytes,
                },
                16,
                &checkpoint,
                &mut BTreeMap::new(),
            )
            .unwrap(),
        vec![3_u8, 4, 5, 6]
    );
}
