use std::num::NonZeroU32;

use crate::round_counts::RoundCounts;
use crate::schedule_count::ScheduleCount;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoundCount {
    Fixed(NonZeroU32),
    PageTableEntries,
    Sequences,
    TokenMultiple(NonZeroU32),
}

impl ScheduleCount for RoundCount {
    type Counts = RoundCounts;

    fn resolve(
        self,
        RoundCounts {
            tokens,
            sequences,
            page_table_entries,
        }: RoundCounts,
    ) -> NonZeroU32 {
        match self {
            Self::Fixed(count) => count,
            Self::PageTableEntries => page_table_entries,
            Self::Sequences => sequences,
            Self::TokenMultiple(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
