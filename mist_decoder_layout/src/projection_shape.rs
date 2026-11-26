use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionShape {
    pub input_width: NonZeroU32,
    pub output_width: NonZeroU32,
}
