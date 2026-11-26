use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[must_use]
pub const fn tiny_capacity_plan() -> CapacityPlan {
    CapacityPlan {
        bytes_per_kv_page: 1,
        kv_page_count: 4,
        state_slot_count: 2,
        max_kv_pages_per_sequence: 3,
        kv_pages_per_state_snapshot: 1,
    }
}
