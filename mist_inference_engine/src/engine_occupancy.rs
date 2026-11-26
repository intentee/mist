use serde::Serialize;

use mist_kv_memory::kv_memory_occupancy::KvMemoryOccupancy;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize)]
pub struct EngineOccupancy {
    pub kv_memory: KvMemoryOccupancy,
    pub queued_requests: usize,
    pub admitted_generations: usize,
    pub admitted_decisions: usize,
}
