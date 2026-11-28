use mist_backend::backend::Backend;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_architecture::tiny_cuda_qwen3_architecture;
use mist_backend_cuda_tests::tiny_recurrent_state_pages::tiny_recurrent_state_pages;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn ungated_attention_prefill_split_across_steps_gives_identical_logits() {
    let architecture = tiny_cuda_qwen3_architecture();
    let mut whole_backend = tiny_cuda_backend(
        &architecture,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let profile = whole_backend.profile();
    let whole = step_vectors(
        &mut whole_backend,
        vec![prefill_sequence(
            0,
            vec![0],
            tiny_recurrent_state_pages(&profile, 0).unwrap(),
            vec![3, 7, 11, 2, 5],
        )],
    )
    .unwrap();
    whole_backend.close().unwrap();
    let mut split_backend = tiny_cuda_backend(
        &architecture,
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let first_part = step_vectors(
        &mut split_backend,
        vec![prefill_sequence(
            0,
            vec![0],
            tiny_recurrent_state_pages(&profile, 0).unwrap(),
            vec![3, 7],
        )],
    )
    .unwrap();
    let second_part = step_vectors(
        &mut split_backend,
        vec![ScheduledSequence {
            first_new_token_position: 2,
            recurrent_state_source: RecurrentStateSource::Resident,
            pages_source: SequencePagesSource::Resident,
            ..prefill_sequence(
                0,
                vec![0],
                tiny_recurrent_state_pages(&profile, 0).unwrap(),
                vec![11, 2, 5],
            )
        }],
    )
    .unwrap();

    assert_eq!([first_part, second_part].concat().concat(), whole.concat());
}
