use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

#[must_use]
pub const fn tiny_capacity_plan() -> CapacityPlan {
    CapacityPlan {
        bytes_per_kv_page: 1,
        kv_page_count: 6,
        batch_row_capacity: 2,
        kv_pages_per_recurrent_state: 1,
        max_kv_pages_per_sequence: 3,
        served_context_tokens: 6,
    }
}
