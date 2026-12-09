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
    #[error("the {argument:?} buffer needs a byte count that overflows usize")]
    RequiredByteCountOverflow { argument: TArgument },
}
