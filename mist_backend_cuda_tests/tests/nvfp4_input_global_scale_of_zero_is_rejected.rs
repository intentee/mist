use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use mist_backend_cuda_tests::tiny_synthetic_shard::TinySyntheticShard;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_weight_upload_encodings::weight_upload_encodings_error::WeightUploadEncodingsError;

#[test]
fn nvfp4_input_global_scale_of_zero_is_rejected() {
    let architecture = tiny_nvfp4_qwen3_5_architecture();

    assert!(matches!(
        tiny_cuda_backend_of_contents(
            &architecture,
            &TinySyntheticShard {
                nvfp4_input_global_scale: 0.0,
            }
            .contents(&architecture)
            .unwrap(),
        ),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::WeightNotEncoded(
                WeightUploadEncodingsError::Nvfp4InputGlobalScaleOrReciprocalNotPositiveFinite { tensor_names, .. }
            )
        )) if tensor_names == [
            "layers.0.mlp.gate_proj.input_global_scale",
            "layers.0.mlp.up_proj.input_global_scale",
        ]
    ));
}
