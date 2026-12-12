use std::num::TryFromIntError;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum SequenceMemoryReservationsError {
    #[error("the KV page count does not fit the 32-bit page indices")]
    KvPageCountExceedsU32(#[source] TryFromIntError),
    #[error("the batch row capacity does not fit the 32-bit sequence slot indices")]
    BatchRowCapacityExceedsU32(#[source] TryFromIntError),
    #[error("the recurrent snapshot slot count does not fit the 32-bit snapshot slot indices")]
    RecurrentStateSnapshotSlotCountExceedsU32(#[source] TryFromIntError),
    #[error(
        "the worst case of the sequence needs {worst_case_kv_pages} KV pages, above the {max_kv_pages_per_sequence} KV pages of one sequence"
    )]
    WorstCaseExceedsMaxKvPagesPerSequence {
        worst_case_kv_pages: u64,
        max_kv_pages_per_sequence: u64,
    },
    #[error(
        "the sequence needs {demand_page_count} pages for its KV cache, its recurrent state and its private snapshots, above the {kv_page_count} pages of the device"
    )]
    DemandExceedsKvPageCount {
        demand_page_count: u64,
        kv_page_count: u64,
    },
}
