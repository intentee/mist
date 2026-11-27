use std::num::NonZeroU32;

use crate::count_expression::CountExpression;
use crate::forward_pass_counts::ForwardPassCounts;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ForwardPassCountExpression {
    Fixed(NonZeroU32),
    PageTableEntries,
    Sequences,
    TokensMultipliedBy(NonZeroU32),
}

impl CountExpression for ForwardPassCountExpression {
    type Counts = ForwardPassCounts;

    fn resolve(
        self,
        ForwardPassCounts {
            tokens,
            sequences,
            page_table_entries,
        }: ForwardPassCounts,
    ) -> NonZeroU32 {
        match self {
            Self::Fixed(count) => count,
            Self::PageTableEntries => page_table_entries,
            Self::Sequences => sequences,
            Self::TokensMultipliedBy(multiple) => tokens.saturating_mul(multiple),
        }
    }
}
