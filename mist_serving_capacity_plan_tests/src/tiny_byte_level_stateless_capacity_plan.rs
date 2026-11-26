use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::tiny_byte_level_capacity_plan::tiny_byte_level_capacity_plan;

#[must_use]
pub const fn tiny_byte_level_stateless_capacity_plan() -> CapacityPlan {
    CapacityPlan {
        kv_pages_per_state_snapshot: 0,
        ..tiny_byte_level_capacity_plan()
    }
}
