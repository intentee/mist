use mist_backend::backend::Backend;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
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
fn snapshot_holding_no_pages_is_rejected_for_a_model_with_recurrent_state() {
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0).unwrap();

    assert!(matches!(
        step_vectors(
            &mut backend,
            vec![ScheduledSequence {
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: Vec::new()
                },
                ..prefill_sequence(0, vec![0], recurrent_state_pages, vec![3])
            }],
        ),
        Err(CudaBackendError::StepNotPlanned(
            CudaStepPlanError::SnapshotPageCountDiffersFromRecurrentState {
                snapshot_kv_page_count: 0,
                ..
            }
        ))
    ));
}
