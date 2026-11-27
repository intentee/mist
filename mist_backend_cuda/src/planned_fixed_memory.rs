use mist_serving_capacity_plan::capacity_plan::CapacityPlan;

use crate::cuda_fixed_memory::CudaFixedMemory;

pub struct PlannedFixedMemory {
    pub fixed_memory: CudaFixedMemory,
    pub capacity_plan: CapacityPlan,
}
