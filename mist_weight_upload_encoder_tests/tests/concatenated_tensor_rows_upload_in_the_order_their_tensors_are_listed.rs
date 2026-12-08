use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::num::NonZeroU32;

use tempfile::TempDir;

use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encoder_tests::written_tensor::WrittenTensor;

#[test]
fn concatenated_tensor_rows_upload_in_the_order_their_tensors_are_listed() {
    let directory = TempDir::new().unwrap();
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[
            WrittenTensor {
                schema_entry: TensorSchemaEntry::new("q".to_owned(), vec![2, 1], &F32Dtype),
                bytes: F32Dtype.encode_from_f32(&[1.0, 2.0]),
            },
            WrittenTensor {
                schema_entry: TensorSchemaEntry::new("k".to_owned(), vec![2, 1], &F32Dtype),
                bytes: F32Dtype.encode_from_f32(&[3.0, 4.0]),
            },
        ],
    )
    .unwrap();

    assert_eq!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::ConcatenatedTensorRows {
                    tensor_row_ranges: vec![
                        TensorRowRanges {
                            tensor_name: "k".to_owned(),
                            row_ranges: vec![RowRange {
                                first_row: 1,
                                row_count: 1,
                            }],
                        },
                        TensorRowRanges {
                            tensor_name: "q".to_owned(),
                            row_ranges: vec![RowRange {
                                first_row: 0,
                                row_count: 2,
                            }],
                        },
                    ],
                    row_width: NonZeroU32::MIN,
                    device_format: DeviceWeightFormat::F32,
                },
                12,
                &checkpoint,
                &mut BTreeMap::new(),
            )
            .unwrap(),
        F32Dtype.encode_from_f32(&[4.0, 1.0, 2.0])
    );
}
