use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_step_metadata_builder::cuda_step_plan_error::CudaStepPlanError;

#[test]
fn recurrent_state_page_count_other_than_the_layout_is_rejected() {
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let mut recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0).unwrap();
    let kv_pages_per_recurrent_state = recurrent_state_pages.len();

    recurrent_state_pages.pop();

    assert!(matches!(
        step_vectors(
            &mut backend,
            vec![prefill_sequence(0, vec![0], recurrent_state_pages, vec![3])],
        ),
        Err(CudaBackendError::StepNotPlanned(CudaStepPlanError::RecurrentStatePageCountDiffersFromLayout {
            sequence_slot: 0,
            assigned_page_count,
            kv_pages_per_recurrent_state: reported_kv_pages_per_recurrent_state,
        })) if assigned_page_count + 1 == kv_pages_per_recurrent_state
            && reported_kv_pages_per_recurrent_state == kv_pages_per_recurrent_state
    ));
}
