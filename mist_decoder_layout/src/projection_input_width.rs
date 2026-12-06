use std::num::NonZeroU32;

use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionInputWidth {
    width: NonZeroU32,
    nvfp4_row_bytes: Option<Nvfp4RowBytes>,
}

impl ProjectionInputWidth {
    #[must_use]
    pub fn of_width(width: NonZeroU32) -> Self {
        Self {
            width,
            nvfp4_row_bytes: Nvfp4RowBytes::of_input_columns(width),
        }
    }

    #[must_use]
    pub const fn nvfp4_row_bytes(&self) -> Option<Nvfp4RowBytes> {
        self.nvfp4_row_bytes
    }

    #[must_use]
    pub const fn width(&self) -> NonZeroU32 {
        self.width
    }
}
