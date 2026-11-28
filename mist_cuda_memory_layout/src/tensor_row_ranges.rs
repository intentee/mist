use crate::row_range::RowRange;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRowRanges {
    pub tensor_name: String,
    pub row_ranges: Vec<RowRange>,
}
