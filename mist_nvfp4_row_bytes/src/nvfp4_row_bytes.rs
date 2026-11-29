use std::num::NonZeroU32;

use crate::constants::NVFP4_ELEMENTS_PER_BLOCK;
use crate::constants::NVFP4_ELEMENTS_PER_PACKED_BYTE;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4RowBytes {
    pub packed_byte_count: NonZeroU32,
    pub block_scale_byte_count: NonZeroU32,
}

impl Nvfp4RowBytes {
    #[must_use]
    pub fn of_input_columns(input_column_count: NonZeroU32) -> Option<Self> {
        input_column_count
            .get()
            .is_multiple_of(Self::block_element_count().get())
            .then(|| {
                NonZeroU32::new(input_column_count.get() / Self::elements_per_packed_byte())
                    .zip(NonZeroU32::new(
                        input_column_count.get() / Self::block_element_count(),
                    ))
                    .map(|(packed_byte_count, block_scale_byte_count)| Self {
                        packed_byte_count,
                        block_scale_byte_count,
                    })
            })
            .flatten()
    }

    #[must_use]
    pub const fn block_element_count() -> NonZeroU32 {
        NVFP4_ELEMENTS_PER_BLOCK
    }

    #[must_use]
    pub const fn elements_per_packed_byte() -> NonZeroU32 {
        NVFP4_ELEMENTS_PER_PACKED_BYTE
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::Nvfp4RowBytes;

    #[test]
    fn whole_blocks_pack_two_elements_per_byte_and_one_scale_per_block() {
        assert_eq!(
            Nvfp4RowBytes::of_input_columns(NonZeroU32::new(2_048).unwrap()),
            Some(Nvfp4RowBytes {
                packed_byte_count: NonZeroU32::new(1_024).unwrap(),
                block_scale_byte_count: NonZeroU32::new(128).unwrap(),
            })
        );
    }

    #[test]
    fn input_columns_that_are_not_whole_blocks_have_no_row_bytes() {
        assert_eq!(
            Nvfp4RowBytes::of_input_columns(NonZeroU32::new(40).unwrap()),
            None
        );
    }
}
