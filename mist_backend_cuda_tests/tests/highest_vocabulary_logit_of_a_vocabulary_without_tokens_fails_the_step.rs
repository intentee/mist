use mist_backend::backend::Backend;
use mist_backend::backend_step::BackendStep;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend_with_empty_vocabulary;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;

#[test]
fn highest_vocabulary_logit_of_a_vocabulary_without_tokens_fails_the_step() {
    let mut backend =
        tiny_cuda_backend_with_empty_vocabulary(&tiny_cuda_qwen3_5_architecture()).unwrap();
    let recurrent_state_pages = tiny_recurrent_state_pages(&backend.profile(), 0).unwrap();

    assert!(matches!(
        backend.run_step(&BackendStep {
            sequences: vec![ScheduledSequence {
                readout: SequenceReadout::LastNewTokenHighestVocabularyLogit,
                ..prefill_sequence(0, vec![0], recurrent_state_pages, vec![3, 7])
            }],
        }),
        Err(CudaBackendError::RowHoldingNoVocabularyLogit {
            sequence_index: 0,
            request_index: 0
        })
    ));
}
