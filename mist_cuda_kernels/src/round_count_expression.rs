use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::round_counts::RoundCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoundCountExpression {
    Fixed(NonZeroU32),
    PageTableEntries,
    Sequences,
    TokensMultipliedBy(NonZeroU32),
}

impl CountExpression for RoundCountExpression {
    type Values = RoundCounts;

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
            Self::TokensMultipliedBy(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
