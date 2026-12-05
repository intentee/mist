use std::iter;

use mist_backend_cuda::planned_cuda_backend::PlannedCudaBackend;
use mist_backend_cuda_tests::rtx5090_planned_cuda_backend::rtx5090_planned_cuda_backend;
use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_model_variant_qwen3_6_35b_a3b::qwen3_6_35b_a3b::Qwen3_6_35bA3b;
use mist_sequence_memory_reservations::sequence_memory_reservations::SequenceMemoryReservations;
use mist_sequence_memory_reservations::sequence_reservation_outcome::SequenceReservationOutcome;

#[test]
fn qwen3_6_35b_a3b_cuda_plan_reserves_89_concurrent_256_token_sequences() {
    let PlannedCudaBackend {
        reserved_backend,
        capacity_plan,
    } = rtx5090_planned_cuda_backend(
        &Qwen3_6_35bA3b::default(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
    )
    .unwrap();
    let mut reservations =
        SequenceMemoryReservations::new(&capacity_plan, &reserved_backend.fixed_memory.profile)
            .unwrap();
    let demand = reservations.kv_page_demand(256, 0).unwrap();

    assert_eq!(
        iter::from_fn(|| match reservations.reserve_sequence(demand) {
            SequenceReservationOutcome::Reserved(_) => Some(()),
            SequenceReservationOutcome::NotEnoughUnreservedKvPages { .. }
            | SequenceReservationOutcome::NoUnreservedSequenceSlot => None,
        })
        .count(),
        89
    );
}
