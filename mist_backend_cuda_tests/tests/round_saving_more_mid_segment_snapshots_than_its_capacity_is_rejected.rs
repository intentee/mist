use mist_backend::backend::Backend;
use mist_backend::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn round_saving_more_mid_segment_snapshots_than_its_capacity_is_rejected() {
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0).unwrap();
    let snapshot_kv_pages: Vec<u32> = (4..)
        .take(usize::try_from(backend.profile().kv_pages_per_recurrent_state).unwrap())
        .collect();

    assert!(matches!(
        step_vectors(
            &mut backend,
            vec![ScheduledSequence {
                recurrent_state_snapshot_saves: vec![
                    RecurrentStateSnapshotSave {
                        token_count: 16,
                        snapshot_kv_pages,
                    };
                    289
                ],
                ..prefill_sequence(0, vec![0], recurrent_state_pages, (0..32).collect())
            }],
        ),
        Err(CudaBackendError::RoundMidSegmentSnapshotsPastCapacity {
            mid_segment_snapshot_count: 289,
            ..
        })
    ));
}
