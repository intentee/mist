use std::num::NonZeroU32;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadoutTensorRows {
    pub tensor_name: String,
    pub first_row: u32,
    pub row_count: NonZeroU32,
}
