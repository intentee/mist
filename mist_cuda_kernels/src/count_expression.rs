use std::num::NonZeroU32;

use crate::count_values::CountValues;

pub trait CountExpression: Copy {
    type Values: CountValues;

    fn resolve(self, values: Self::Values) -> NonZeroU32;
}
