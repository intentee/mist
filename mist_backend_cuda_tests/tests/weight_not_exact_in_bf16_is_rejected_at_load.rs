use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_architecture::tiny_cuda_qwen3_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_dtype_f32::f32_dtype::F32Dtype;
use mist_model_architecture_qwen3::qwen3_architecture::Qwen3Architecture;
use mist_model_architecture_qwen3::qwen3_checkpoint_weight_dtypes::Qwen3CheckpointWeightDtypes;
use mist_weight_upload_encodings::weight_upload_encodings_error::WeightUploadEncodingsError;

#[test]
fn weight_not_exact_in_bf16_is_rejected_at_load() {
    let architecture = tiny_cuda_qwen3_architecture();

    assert!(matches!(
        tiny_cuda_backend(
            &Qwen3Architecture {
                checkpoint_weight_dtypes: Qwen3CheckpointWeightDtypes {
                    projections: &F32Dtype,
                    ..architecture.checkpoint_weight_dtypes
                },
                ..architecture
            },
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates
        ),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::WeightNotEncoded(
                WeightUploadEncodingsError::WeightNotExactInBf16 { tensor_name }
            )
        )) if tensor_name == "layers.0.self_attn.q_proj.weight"
    ));
}
