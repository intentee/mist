#[derive(Debug, Eq, PartialEq)]
#[must_use = "reserved KV pages that are not released stay reserved"]
pub enum KvPagesReservationOutcome {
    Reserved { kv_pages: Vec<u32> },
    NotEnoughUnreservedKvPages { required: u64, unreserved: u64 },
}
