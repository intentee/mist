use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::per_round_counts::PerRoundCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PerRoundCountExpression {
    Fixed(NonZeroU32),
    PageTableEntries,
    Sequences,
    TokensMultipliedBy(NonZeroU32),
}

impl CountExpression for PerRoundCountExpression {
    type Values = PerRoundCounts;

    fn resolve(
        self,
        PerRoundCounts {
            tokens,
            sequences,
            page_table_entries,
        }: PerRoundCounts,
    ) -> NonZeroU32 {
        match self {
            Self::Fixed(count) => count,
            Self::PageTableEntries => page_table_entries,
            Self::Sequences => sequences,
            Self::TokensMultipliedBy(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
