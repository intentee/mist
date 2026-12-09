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
use mist_cuda_step_metadata_builder::cuda_step_plan_error::CudaStepPlanError;

#[test]
fn final_hidden_state_offset_past_the_new_tokens_is_rejected() {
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
                readout: SequenceReadout::FinalHiddenStates {
                    new_token_offsets: vec![2]
                },
                ..prefill_sequence(0, vec![0], recurrent_state_pages, vec![3, 7])
            }],
        ),
        Err(CudaBackendError::StepNotPlanned(
            CudaStepPlanError::NewTokenOffsetOutsideNewTokens {
                new_token_offset: 2,
                new_token_count: 2,
                ..
            }
        ))
    ));
}
