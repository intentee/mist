use thiserror::Error;

use mist_sequence_memory_reservations::sequence_memory_reservations_error::SequenceMemoryReservationsError;

#[derive(Debug, Error)]
pub enum AdmissionControllerError {
    #[error(
        "the queue holds a device's worth of KV pages: the request needs {required}, the queue has {queue_unreserved} left"
    )]
    QueueOverCapacityKvPages {
        required: u64,
        queue_unreserved: u64,
    },
    #[error("the queue holds a device's worth of sequences, one per batch row")]
    QueueOverCapacityBatchRows,
    #[error("the request can never start on this device")]
    RequestCanNeverStart(#[source] SequenceMemoryReservationsError),
    #[error("the sequence memory reservations cannot be created from the capacity plan")]
    SequenceMemoryReservationsNotCreatable(#[source] SequenceMemoryReservationsError),
}
