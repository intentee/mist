use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn final_hidden_state_offset_past_the_new_tokens_is_rejected() {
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
                readout: SequenceReadout::FinalHiddenStates {
                    new_token_offsets: vec![2]
                },
                ..prefill_sequence(0, vec![0], vec![3, 7])
            }],
        ),
        Err(CudaBackendError::NewTokenOffsetOutsideNewTokens {
            new_token_offset: 2,
            new_token_count: 2,
            ..
        })
    ));
}
