use std::num::NonZeroU32;

use crate::count_values::CountValues;

pub trait CountExpression: Copy {
    type Values: CountValues;

    fn resolve(self, counts: Self::Values) -> NonZeroU32;
}
