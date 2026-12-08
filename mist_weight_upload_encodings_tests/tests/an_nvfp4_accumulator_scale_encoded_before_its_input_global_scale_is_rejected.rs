use std::collections::BTreeMap;
use std::collections::BTreeSet;

use tempfile::TempDir;

use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_decoder_layout::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_decoder_layout::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;
use mist_weight_upload_encodings::weight_upload_encodings_error::WeightUploadEncodingsError;
use mist_weight_upload_encodings_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encodings_tests::written_tensor::WrittenTensor;

#[test]
fn an_nvfp4_accumulator_scale_encoded_before_its_input_global_scale_is_rejected() {
    let directory = TempDir::new().unwrap();
    let projection = Nvfp4ProjectionWeights::of_module(
        "gate".to_owned(),
        Nvfp4WeightGlobalScaleForm::F32OneElement,
    );
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[WrittenTensor {
            schema_entry: TensorSchemaEntry::new(
                projection.tensor_names.weight_global_scale.clone(),
                vec![1],
                &F32Dtype,
            ),
            bytes: F32Dtype.encode_from_f32(&[2.0]),
        }],
    )
    .unwrap();

    assert!(matches!(
        WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::Nvfp4AccumulatorScales {
                    projections: vec![projection],
                },
                4,
                &checkpoint,
                &mut BTreeMap::new(),
            ),
        Err(WeightUploadEncodingsError::Nvfp4InputGlobalScaleNotEncodedBeforeItsAccumulatorScale {
            input_global_scale_tensor_name,
            ..
        }) if input_global_scale_tensor_name == "gate.input_global_scale"
    ));
}
