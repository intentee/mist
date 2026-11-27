use std::num::NonZeroU32;

use crate::count_values::CountValues;

pub trait CountExpression: Copy {
    type Counts: CountValues;

    fn resolve(self, counts: Self::Counts) -> NonZeroU32;
}
