use std::num::TryFromIntError;

use thiserror::Error;

use mist_sequence_memory_reservations::sequence_memory_reservations_error::SequenceMemoryReservationsError;

#[derive(Debug, Error)]
pub enum KvMemoryError {
    #[error("the sequence memory reservations cannot be created from the capacity plan")]
    ReservationsNotCreatable(#[source] SequenceMemoryReservationsError),
    #[error("the KV page size does not fit in memory-sized integers")]
    TokensPerKvPageExceedsUsize(#[source] TryFromIntError),
}
