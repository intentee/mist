use std::collections::BTreeMap;
use std::collections::BTreeSet;

use tempfile::TempDir;

use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_dtype::dtype::Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;
use mist_transformer_decoder_tensor_inventory::nvfp4_projection_weights::Nvfp4ProjectionWeights;
use mist_transformer_decoder_tensor_inventory::nvfp4_weight_global_scale_form::Nvfp4WeightGlobalScaleForm;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;
use mist_weight_upload_encoder_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encoder_tests::written_tensor::WrittenTensor;

#[test]
fn an_nvfp4_input_global_scale_of_zero_is_rejected() {
    let directory = TempDir::new().unwrap();
    let [gate, up] = ["gate", "up"].map(|module_name| {
        Nvfp4ProjectionWeights::of_module(
            module_name.to_owned(),
            Nvfp4WeightGlobalScaleForm::F32OneElement,
        )
    });
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[
            WrittenTensor {
                schema_entry: TensorSchemaEntry::new(
                    gate.tensor_names.input_global_scale.clone(),
                    vec![1],
                    &F32Dtype,
                ),
                bytes: F32Dtype.encode_from_f32(&[0.0]),
            },
            WrittenTensor {
                schema_entry: TensorSchemaEntry::new(
                    up.tensor_names.input_global_scale.clone(),
                    vec![1],
                    &F32Dtype,
                ),
                bytes: F32Dtype.encode_from_f32(&[0.0]),
            },
        ],
    )
    .unwrap();

    assert!(matches!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::Nvfp4InputGlobalScales {
                    projections_by_shared_input: vec![vec![gate, up]],
                },
                8,
                &checkpoint,
                &mut BTreeMap::new(),
            ),
        Err(WeightUploadEncoderError::Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite { tensor_names, .. })
            if tensor_names == ["gate.input_global_scale", "up.input_global_scale"]
    ));
}
