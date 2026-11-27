use std::num::NonZeroU32;

use crate::counts::Counts;

pub trait CountExpression: Copy {
    type Counts: Counts;

    fn resolve(self, counts: Self::Counts) -> NonZeroU32;
}
