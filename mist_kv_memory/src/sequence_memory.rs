use mist_prefix_cache::resumable_prefix::ResumablePrefix;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;

#[derive(Debug, Eq, PartialEq)]
pub struct SequenceMemory {
    pub reservation: SequenceReservation,
    pub resumable_prefix: ResumablePrefix,
}
