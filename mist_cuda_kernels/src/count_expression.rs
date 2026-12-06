use std::num::NonZeroU32;

use crate::counts::Counts;
use crate::round_counts::RoundCounts;

pub trait CountExpression: Copy + PartialEq {
    type Counts: Counts;
    type RoundCounts: RoundCounts<Counts = Self::Counts>;

    fn resolve(self, round_counts: &Self::RoundCounts) -> NonZeroU32;
}
