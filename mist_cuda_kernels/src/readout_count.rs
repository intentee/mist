use std::num::NonZeroU32;

use crate::readout_counts::ReadoutCounts;
use crate::schedule_count::ScheduleCount;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReadoutCount {
    ReadoutRows,
    Tokens,
}

impl ScheduleCount for ReadoutCount {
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
