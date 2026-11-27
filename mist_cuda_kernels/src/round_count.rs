use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::round_counts::RoundCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoundCount {
    Fixed(NonZeroU32),
    PageTableEntries,
    Sequences,
    TokensTimes(NonZeroU32),
}

impl CountExpression for RoundCount {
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
            Self::TokensTimes(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
