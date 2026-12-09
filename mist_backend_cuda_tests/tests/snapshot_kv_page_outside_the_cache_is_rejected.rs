use mist_backend::backend::Backend;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_kv_page_count::tiny_kv_page_count;
use mist_backend_cuda_tests::tiny_kv_pages_past_the_pool::tiny_kv_pages_past_the_pool;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_step_metadata_builder::cuda_step_plan_error::CudaStepPlanError;

#[test]
fn snapshot_kv_page_outside_the_cache_is_rejected() {
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = backend.profile();
    let recurrent_state_pages = tiny_recurrent_state_pages(&profile, 0).unwrap();
    let kv_page_count = u32::try_from(tiny_kv_page_count(&profile)).unwrap();

    assert!(matches!(
        step_vectors(
            &mut backend,
            vec![ScheduledSequence {
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: tiny_kv_pages_past_the_pool(&profile).unwrap()
                },
                ..prefill_sequence(0, vec![0], recurrent_state_pages, vec![3])
            }],
        ),
        Err(CudaBackendError::StepNotPlanned(CudaStepPlanError::SnapshotKvPageOutsideCache {
            snapshot_kv_page,
            kv_page_count: reported_kv_page_count,
            ..
        })) if snapshot_kv_page == kv_page_count && reported_kv_page_count == kv_page_count
    ));
}
