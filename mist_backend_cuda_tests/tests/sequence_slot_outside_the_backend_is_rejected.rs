use mist_backend::backend::Backend;
use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::prefill_sequence::prefill_sequence;
use mist_backend_cuda_tests::step_vectors::step_vectors;
use mist_backend_cuda_tests::tiny_cuda_backend::tiny_cuda_backend;
use mist_backend_cuda_tests::tiny_cuda_qwen3_5_architecture::tiny_cuda_qwen3_5_architecture;
use mist_cuda_arena_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_step_metadata_builder::cuda_step_plan_error::CudaStepPlanError;

#[test]
fn sequence_slot_outside_the_backend_is_rejected() {
    let mut backend = tiny_cuda_backend(
        &tiny_cuda_qwen3_5_architecture(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let batch_row_capacity = backend.profile().batch_row_capacity;
    let sequence_slot = u32::try_from(batch_row_capacity).unwrap();

    assert!(matches!(
        step_vectors(
            &mut backend,
            vec![prefill_sequence(sequence_slot, vec![0], Vec::new(), vec![3])],
        ),
        Err(CudaBackendError::StepNotPlanned(CudaStepPlanError::SequenceSlotOutsideBackend {
            sequence_slot: reported_sequence_slot,
            sequence_slot_count,
        })) if reported_sequence_slot == sequence_slot
            && u64::try_from(sequence_slot_count).unwrap() == batch_row_capacity
    ));
}
