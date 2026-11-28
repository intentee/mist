use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::tiny_capacity_plan::tiny_capacity_plan;

#[must_use]
pub const fn tiny_byte_level_capacity_plan() -> CapacityPlan {
    CapacityPlan {
        kv_page_count: 194,
        max_kv_pages_per_sequence: 96,
        served_context_tokens: 1_536,
        ..tiny_capacity_plan()
    }
}
