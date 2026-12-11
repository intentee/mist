use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_decoder_layout_fixtures::tiny_nvfp4_decoder::tiny_nvfp4_decoder;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;

#[test]
fn nvfp4_input_global_scale_of_zero_is_rejected() {
    let spec = tiny_nvfp4_decoder();

    assert!(matches!(
        tiny_cuda_backend_of_contents(
            spec,
            &TinySyntheticShard {
                nvfp4_input_global_scale: 0.0,
            }
            .contents(spec)
            .unwrap(),
        ),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::WeightNotEncoded(
                WeightUploadEncoderError::Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite { tensor_names, .. }
            )
        )) if tensor_names == [
            "model.language_model.layers.0.mlp.gate_proj.input_global_scale",
            "model.language_model.layers.0.mlp.up_proj.input_global_scale",
        ]
    ));
}
