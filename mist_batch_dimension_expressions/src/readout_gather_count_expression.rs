use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::readout_gather_counts::ReadoutGatherCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutGatherCountExpression {
    FinalHiddenRows,
    ReadoutRows,
}

impl CountExpression for ReadoutGatherCountExpression {
    type Counts = ReadoutGatherCounts;
    type RoundCounts = ReadoutGatherCounts;

    fn resolve(
        self,
        &ReadoutGatherCounts {
            final_hidden_state_rows,
            readout_rows,
        }: &ReadoutGatherCounts,
    ) -> NonZeroU32 {
        match self {
            Self::FinalHiddenRows => final_hidden_state_rows,
            Self::ReadoutRows => readout_rows,
        }
    }
}
