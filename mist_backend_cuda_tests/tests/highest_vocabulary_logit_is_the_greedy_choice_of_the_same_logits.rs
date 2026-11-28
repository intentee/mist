use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_token_sampler::finite_logits::FiniteLogits;
use mist_token_sampler::highest_logit::HighestLogit;

#[test]
fn highest_vocabulary_logit_is_the_greedy_choice_of_the_same_logits() {
    let prompt_token_ids = vec![3, 7, 11, 2, 5];
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = backend.profile();
    let BackendStepOutput { sequences } = backend
        .run_step(&BackendStep {
            sequences: vec![
                ScheduledSequence {
                    readout: SequenceReadout::LastNewTokenLogits,
                    ..prefill_sequence(
                        0,
                        vec![0],
                        tiny_recurrent_state_pages(&profile, 0).unwrap(),
                        prompt_token_ids.clone(),
                    )
                },
                ScheduledSequence {
                    readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                    ..prefill_sequence(
                        1,
                        vec![1],
                        tiny_recurrent_state_pages(&profile, 1).unwrap(),
                        prompt_token_ids,
                    )
                },
            ],
        })
        .unwrap();
    let [
        SequenceReadoutOutput {
            vectors: every_logit_rows,
            ..
        },
        SequenceReadoutOutput {
            highest_vocabulary_logits,
            ..
        },
    ] = <[SequenceReadoutOutput; 2]>::try_from(sequences).unwrap();
    assert_eq!(
        highest_vocabulary_logits,
        [HighestLogit::Finite(
            FiniteLogits::new(every_logit_rows.into_iter().next().unwrap())
                .unwrap()
                .highest()
        )]
    );
}
