use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::readout_counts::ReadoutCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutCount {
    ReadoutRows,
    Tokens,
}

impl CountExpression for ReadoutCount {
    type Counts = ReadoutCounts;

    fn resolve(
        self,
        ReadoutCounts {
            tokens,
            readout_rows,
        }: ReadoutCounts,
    ) -> NonZeroU32 {
        match self {
            Self::ReadoutRows => readout_rows,
            Self::Tokens => tokens,
        }
    }
}
