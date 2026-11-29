use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_of_contents;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard::SyntheticSafetensorsShard;

#[test]
fn nvfp4_projections_reading_one_input_with_different_input_global_scales_are_rejected() {
    let architecture = tiny_nvfp4_qwen3_5_architecture();

    assert!(matches!(
        tiny_cuda_backend_of_contents(
            &architecture,
            &SyntheticSafetensorsShard { seed: 1 }
                .generate_contents(&architecture)
                .unwrap(),
        ),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::Nvfp4InputGlobalScalesDiffer { tensor_names, .. }
        )) if tensor_names == [
            "layers.0.mlp.gate_proj.input_global_scale",
            "layers.0.mlp.up_proj.input_global_scale",
        ]
    ));
}
