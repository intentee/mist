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
use mist_weight_upload_encoder_tests::written_checkpoint::written_checkpoint;
use mist_weight_upload_encoder_tests::written_tensor::WrittenTensor;

#[test]
fn nvfp4_accumulator_scales_multiply_the_reciprocals_of_the_input_and_weight_global_scales() {
    let directory = TempDir::new().unwrap();
    let projection = Nvfp4ProjectionWeights::of_module(
        "gate".to_owned(),
        Nvfp4WeightGlobalScaleForm::F32OneElement,
    );
    let checkpoint = written_checkpoint(
        &directory.path().join("model.safetensors"),
        &[
            WrittenTensor {
                schema_entry: TensorSchemaEntry::new(
                    projection.tensor_names.input_global_scale.clone(),
                    vec![1],
                    &F32Dtype,
                ),
                bytes: F32Dtype.encode_from_f32(&[4.0]),
            },
            WrittenTensor {
                schema_entry: TensorSchemaEntry::new(
                    projection.tensor_names.weight_global_scale.clone(),
                    vec![1],
                    &F32Dtype,
                ),
                bytes: F32Dtype.encode_from_f32(&[2.0]),
            },
        ],
    )
    .unwrap();
    let mut encodings =
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new());
    let mut input_global_scale_by_its_tensor_name = BTreeMap::new();

    encodings
        .encoded(
            &WeightUploadSource::Nvfp4InputGlobalScales {
                projections_by_shared_input: vec![vec![projection.clone()]],
            },
            8,
            &checkpoint,
            &mut input_global_scale_by_its_tensor_name,
        )
        .unwrap();

    assert_eq!(
        encodings
            .encoded(
                &WeightUploadSource::Nvfp4AccumulatorScales {
                    projections: vec![projection],
                },
                4,
                &checkpoint,
                &mut input_global_scale_by_its_tensor_name,
            )
            .unwrap(),
        F32Dtype.encode_from_f32(&[0.125])
    );
}
