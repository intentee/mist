use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn snapshot_holding_no_pages_is_rejected_for_a_model_with_recurrent_state() {
    assert!(matches!(
        step_vectors(
            &mut tiny_cuda_backend(
                &tiny_cuda_qwen3_5_architecture(),
                8,
                3,
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates
            )
            .unwrap(),
            vec![ScheduledSequence {
                recurrent_state_source: RecurrentStateSource::Snapshot {
                    snapshot_kv_pages: Vec::new()
                },
                ..prefill_sequence(0, vec![0], vec![3])
            }],
        ),
        Err(CudaBackendError::SnapshotKvPagesHoldLessThanStateSlot {
            snapshot_kv_page_count: 0,
            snapshot_byte_count: 0,
            ..
        })
    ));
}
