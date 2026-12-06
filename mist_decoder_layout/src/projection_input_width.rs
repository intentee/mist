use std::num::NonZeroU32;

use mist_nvfp4_row_bytes::nvfp4_row_bytes::Nvfp4RowBytes;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProjectionInputWidth {
    columns: NonZeroU32,
    nvfp4_row_bytes: Option<Nvfp4RowBytes>,
}

impl ProjectionInputWidth {
    #[must_use]
    pub fn of_columns(columns: NonZeroU32) -> Self {
        Self {
            columns,
            nvfp4_row_bytes: Nvfp4RowBytes::of_input_columns(columns),
        }
    }

    #[must_use]
    pub const fn of_nvfp4_row_bytes(nvfp4_row_bytes: Nvfp4RowBytes) -> Self {
        Self {
            columns: nvfp4_row_bytes.columns(),
            nvfp4_row_bytes: Some(nvfp4_row_bytes),
        }
    }

    #[must_use]
    pub const fn columns(&self) -> NonZeroU32 {
        self.columns
    }

    #[must_use]
    pub const fn nvfp4_row_bytes(&self) -> Option<Nvfp4RowBytes> {
        self.nvfp4_row_bytes
    }
}
