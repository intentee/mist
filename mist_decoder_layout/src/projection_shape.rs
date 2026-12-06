use std::num::NonZeroU32;

use crate::projection_input_width::ProjectionInputWidth;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionShape {
    pub input_width: ProjectionInputWidth,
    pub output_width: NonZeroU32,
}
