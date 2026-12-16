use thiserror::Error;

/// Failure returned when encoding or decoding a bit-exact `DFloat11` BF16 weight matrix.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
pub enum Dfloat11Error {
    /// Input BF16 slice or exponent histogram is empty.
    #[error("DFloat11 input must contain at least one BF16 element or non-zero exponent count")]
    EmptyInput,
    /// Input byte length is not a multiple of two bytes per BF16 element.
    #[error("BF16 byte length {byte_count} is not a multiple of 2")]
    OddBf16ByteCount { byte_count: usize },
    /// Element count exceeds the maximum representable 32-bit bitstream limit.
    #[error("DFloat11 element count {element_count} exceeds limit {max_elements}")]
    ElementCountExceedsLimit {
        element_count: usize,
        max_elements: u32,
    },
    /// Decoded bitstream is truncated or contains an undecodable prefix.
    #[error("corrupt DFloat11 bitstream at element {element_index}")]
    CorruptBitstream { element_index: usize },
    /// Encoded metadata arrays do not match the declared element count.
    #[error("DFloat11 buffer sizes do not match {element_count} elements")]
    MalformedEncodedMatrix { element_count: usize },
}
