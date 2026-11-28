use serde::Serialize;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct KvMemoryOccupancy {
    pub unreserved_kv_pages: u64,
    pub evictable_kv_pages: u64,
    pub unreserved_sequence_slots: u64,
}
