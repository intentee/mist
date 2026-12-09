use mist_backend::backend::Backend;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_kernel_families::kernel_families_error::KernelFamiliesError;

#[test]
fn token_id_outside_the_embedding_traps_a_round_without_readouts() {
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0).unwrap();

    let stepped = step_vectors(
        &mut backend,
        vec![ScheduledSequence {
            readout: SequenceReadout::Nothing,
            ..prefill_sequence(0, vec![0], recurrent_state_pages, vec![3, 32])
        }],
    );

    assert!(
        matches!(
            stepped,
            Err(CudaBackendError::RoundWorkNotCompleted(
                KernelFamiliesError::QueuedKernelsNotCompleted {
                    source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 })
                }
            ))
        ),
        "{stepped:?}"
    );
}
