use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::backend_step_output::BackendStepOutput;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend::sequence_readout_output::SequenceReadoutOutput;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_qwen3_5_backend_with_non_finite_embedding_row;
use mist_token_sampler::highest_logit::HighestLogit;

#[test]
fn highest_vocabulary_logit_of_a_non_finite_logit_reports_its_token_id() {
    let BackendStepOutput { sequences } =
        tiny_cuda_qwen3_5_backend_with_non_finite_embedding_row(9)
            .unwrap()
            .run_step(&BackendStep {
                sequences: vec![ScheduledSequence {
                    readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                    ..prefill_sequence(0, vec![0], vec![3, 7, 11])
                }],
            })
            .unwrap();

    assert_eq!(
        sequences
            .into_iter()
            .flat_map(
                |SequenceReadoutOutput {
                     highest_vocabulary_logits,
                     ..
                 }| highest_vocabulary_logits
            )
            .collect::<Vec<HighestLogit>>(),
        [HighestLogit::NonFinite {
            lowest_non_finite_token_id: 9
        }]
    );
}
