use std::num::NonZeroU32;

use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

use crate::projection_input_width::ProjectionInputWidth;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionShape {
    pub input_width: NonZeroU32,
    pub output_width: NonZeroU32,
    input_nvfp4_row_bytes: Option<Nvfp4RowBytes>,
}

impl ProjectionShape {
    #[must_use]
    pub const fn of_input(input: ProjectionInputWidth, output_width: NonZeroU32) -> Self {
        Self {
            input_width: input.width(),
            output_width,
            input_nvfp4_row_bytes: input.nvfp4_row_bytes(),
        }
    }

    #[must_use]
    pub const fn input_nvfp4_row_bytes(&self) -> Option<Nvfp4RowBytes> {
        self.input_nvfp4_row_bytes
    }
}
