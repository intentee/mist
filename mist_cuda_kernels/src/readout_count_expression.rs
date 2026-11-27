use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::readout_counts::ReadoutCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutCountExpression {
    FinalHiddenRows,
    ReadoutRows,
}

impl CountExpression for ReadoutCountExpression {
    type Values = ReadoutCounts;

    fn resolve(
        self,
        ReadoutCounts {
            final_hidden_rows,
            readout_rows,
        }: ReadoutCounts,
    ) -> NonZeroU32 {
        match self {
            Self::FinalHiddenRows => final_hidden_rows,
            Self::ReadoutRows => readout_rows,
        }
    }
}
