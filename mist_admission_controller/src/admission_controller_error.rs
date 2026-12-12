use thiserror::Error;

use mist_kv_memory::kv_memory_error::KvMemoryError;
use mist_sequence_memory_reservations::sequence_memory_reservations_error::SequenceMemoryReservationsError;

#[derive(Debug, Error)]
pub enum AdmissionControllerError {
    #[error("the KV memory cannot release a sequence")]
    SequenceReleaseFailed(#[source] KvMemoryError),
    #[error(
        "the queue holds a device's worth of KV pages: the request needs {required}, the queue has {queue_unreserved} left"
    )]
    QueueOverCapacityKvPages {
        required: u64,
        queue_unreserved: u64,
    },
    #[error("the queue holds a device's worth of sequences, one per batch row")]
    QueueOverCapacityBatchRows,
    #[error("the KV memory cannot reserve memory for a queued request")]
    QueuedRequestKvMemoryFailed(#[source] KvMemoryError),
    #[error("the request exceeds single-sequence capacity on this device")]
    RequestExceedsSequenceCapacity(#[source] SequenceMemoryReservationsError),
    #[error("the KV memory cannot reserve memory for a submitted request")]
    SubmittedRequestKvMemoryFailed(#[source] KvMemoryError),
}
