use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepCapacity {
    pub token_budget: NonZeroU32,
    pub batch_row_capacity: NonZeroU32,
    pub page_table_entry_capacity: NonZeroU32,
}
