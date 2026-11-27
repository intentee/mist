use std::ffi::c_uint;
use std::num::NonZeroU32;

use crate::constants::MAX_THREADS_PER_BLOCK;
use crate::constants::THREADS_PER_WARP;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LaunchShape {
    pub block_count_x: c_uint,
    pub block_count_y: c_uint,
    pub threads_per_block: c_uint,
}

impl LaunchShape {
    pub(crate) const fn projection(row_count: NonZeroU32, output_column_count: NonZeroU32) -> Self {
        let output_columns_per_block = Self::output_columns_per_block(output_column_count);

        Self {
            block_count_x: row_count.get(),
            block_count_y: output_column_count.get().div_ceil(output_columns_per_block),
            threads_per_block: output_columns_per_block.saturating_mul(THREADS_PER_WARP),
        }
    }

    pub(crate) const fn output_columns_per_block(output_column_count: NonZeroU32) -> c_uint {
        let output_column_count = output_column_count.get();
        let max_output_columns_per_block = MAX_THREADS_PER_BLOCK / THREADS_PER_WARP;

        if output_column_count < max_output_columns_per_block {
            output_column_count
        } else {
            max_output_columns_per_block
        }
    }
}
