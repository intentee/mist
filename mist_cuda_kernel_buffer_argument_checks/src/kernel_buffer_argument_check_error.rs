use std::num::NonZeroU32;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum KernelBufferArgumentCheckError<TArgument> {
    #[error(
        "the {argument:?} buffer needs {required_byte_count} bytes, but its allocation holds {allocation_byte_count}"
    )]
    BufferTooSmall {
        argument: TArgument,
        required_byte_count: usize,
        allocation_byte_count: usize,
    },
    #[error(
        "{argument:?} reads {column_count} columns from column {first_column}, past the {row_column_count} columns of each token row"
    )]
    ColumnsPastRowEnd {
        argument: TArgument,
        first_column: u32,
        column_count: u64,
        row_column_count: NonZeroU32,
    },
    #[error("the {argument:?} buffer needs a byte count that overflows usize")]
    RequiredByteCountOverflow { argument: TArgument },
}
