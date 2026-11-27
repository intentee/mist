use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;

#[test]
fn step_without_readouts_returns_no_vectors() {
    assert_eq!(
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
                readout: SequenceReadout::Nothing,
                ..prefill_sequence(0, vec![0], vec![3, 7])
            }],
        )
        .unwrap(),
        [Vec::<Vec<f64>>::new()]
    );
}
