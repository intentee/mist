use mist_backend::backend::Backend;
use mist_backend::backend_profile::BackendProfile;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn backend_reports_its_embedding_rows_and_batch_rows() {
    let backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let BackendProfile {
        tokens_per_kv_page,
        step_token_budget,
        batch_row_capacity,
        ..
    } = backend.profile();

    assert_eq!(
        [
            u64::from(backend.embedding_row_count()),
            tokens_per_kv_page.get(),
            step_token_budget.get(),
            batch_row_capacity,
        ],
        [32, 64, 2048, 256]
    );
}
