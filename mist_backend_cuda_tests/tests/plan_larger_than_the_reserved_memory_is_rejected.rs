use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_backend_error::TinyCudaBackendError;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn plan_larger_than_the_reserved_memory_is_rejected() {
    assert!(matches!(
        tiny_cuda_backend(
            &tiny_cuda_qwen3_5_architecture(),
            8_000_000,
            3,
            CudaLogitReadout::Enabled,
            &CudaHiddenStateReadout::FinalHiddenStates
        ),
        Err(TinyCudaBackendError::BackendNotLoaded(
            CudaBackendError::LaidOutMemoryExceedsReservation { .. }
        ))
    ));
}
