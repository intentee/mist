use crate::sequence_reservation::SequenceReservation;

#[derive(Debug, Eq, PartialEq)]
#[must_use = "a reservation that is not released keeps its memory reserved"]
pub enum SequenceReservationOutcome {
    Reserved(SequenceReservation),
    NotEnoughUnreservedKvPages { required: u64, unreserved: u64 },
    NoUnreservedSequenceSlot,
}
