use std::num::NonZeroU32;

use crate::constants::NVFP4_ELEMENTS_PER_BLOCK;
use crate::constants::NVFP4_ELEMENTS_PER_PACKED_BYTE;
use crate::constants::NVFP4_PACKED_BYTES_PER_BLOCK;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Nvfp4RowBytes {
    columns: NonZeroU32,
    packed_byte_count: NonZeroU32,
    block_scale_byte_count: NonZeroU32,
}

impl Nvfp4RowBytes {
    #[must_use]
    pub fn of_input_columns(columns: NonZeroU32) -> Option<Self> {
        columns
            .get()
            .is_multiple_of(Self::block_element_count().get())
            .then(|| {
                NonZeroU32::new(columns.get() / Self::elements_per_packed_byte())
                    .zip(NonZeroU32::new(columns.get() / Self::block_element_count()))
                    .map(|(packed_byte_count, block_scale_byte_count)| Self {
                        columns,
                        packed_byte_count,
                        block_scale_byte_count,
                    })
            })
            .flatten()
    }

    #[must_use]
    pub const fn of_one_block() -> Self {
        Self {
            columns: NVFP4_ELEMENTS_PER_BLOCK,
            packed_byte_count: NVFP4_PACKED_BYTES_PER_BLOCK,
            block_scale_byte_count: NonZeroU32::MIN,
        }
    }

    #[must_use]
    pub const fn widest(self, other: Self) -> Self {
        if other.columns.get() > self.columns.get() {
            other
        } else {
            self
        }
    }

    #[must_use]
    pub const fn block_element_count() -> NonZeroU32 {
        NVFP4_ELEMENTS_PER_BLOCK
    }

    #[must_use]
    pub const fn block_scale_byte_count(self) -> NonZeroU32 {
        self.block_scale_byte_count
    }

    #[must_use]
    pub const fn columns(self) -> NonZeroU32 {
        self.columns
    }

    #[must_use]
    pub const fn elements_per_packed_byte() -> NonZeroU32 {
        NVFP4_ELEMENTS_PER_PACKED_BYTE
    }

    #[must_use]
    pub const fn packed_byte_count(self) -> NonZeroU32 {
        self.packed_byte_count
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
                columns: NonZeroU32::new(2_048).unwrap(),
                packed_byte_count: NonZeroU32::new(1_024).unwrap(),
                block_scale_byte_count: NonZeroU32::new(128).unwrap(),
            })
        );
    }

    #[test]
    fn one_block_has_the_row_bytes_of_its_input_columns() {
        assert_eq!(
            Some(Nvfp4RowBytes::of_one_block()),
            Nvfp4RowBytes::of_input_columns(Nvfp4RowBytes::block_element_count())
        );
    }

    #[test]
    fn the_wider_of_two_row_bytes_is_kept_whichever_comes_first() {
        let narrower = Nvfp4RowBytes::of_input_columns(NonZeroU32::new(32).unwrap()).unwrap();
        let wider = Nvfp4RowBytes::of_input_columns(NonZeroU32::new(64).unwrap()).unwrap();

        assert_eq!(
            [narrower.widest(wider), wider.widest(narrower)],
            [wider, wider]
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
