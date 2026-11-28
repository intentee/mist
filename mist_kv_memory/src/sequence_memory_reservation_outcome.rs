use crate::sequence_memory::SequenceMemory;

#[derive(Debug, Eq, PartialEq)]
#[must_use = "reserved sequence memory that is not released stays reserved"]
pub enum SequenceMemoryReservationOutcome {
    Reserved(SequenceMemory),
    NotEnoughKvPages { required: u64, available: u64 },
    NoUnreservedSequenceSlot,
}
