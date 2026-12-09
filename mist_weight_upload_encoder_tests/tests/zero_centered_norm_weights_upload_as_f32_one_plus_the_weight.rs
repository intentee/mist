use std::collections::BTreeMap;
use std::collections::BTreeSet;

use tempfile::TempDir;

use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::rms_norm_weight_form::RmsNormWeightForm;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encoder_tests::written_tensor::WrittenTensor;

#[test]
fn zero_centered_norm_weights_upload_as_f32_one_plus_the_weight() {
    let directory = TempDir::new().unwrap();
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new("norm".to_owned(), vec![2], &Bf16Dtype),
            bytes: Bf16Dtype.encode_from_f32(&[0.5, -2.0]),
        }],
    )
    .unwrap();

    assert_eq!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::NormScales {
                    tensor_name: "norm".to_owned(),
                    weight_form: RmsNormWeightForm::ZeroCentered,
                },
                8,
                &checkpoint,
                &mut BTreeMap::new(),
            )
            .unwrap(),
        F32Dtype.encode_from_f32(&[1.5, -1.0])
    );
}
