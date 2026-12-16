use std::fmt;

/// Named device buffer arguments checked before launching `dfloat11_decompress_bf16`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Dfloat11BufferArgument {
    CodebookWords,
    SignMantissa,
    ExponentBitstream,
    BlockBitOffsets,
    ThreadBitOffsets,
    OutputBf16,
}

impl fmt::Display for Dfloat11BufferArgument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::CodebookWords => "codebook_words",
            Self::SignMantissa => "sign_mantissa",
            Self::ExponentBitstream => "exponent_bitstream",
            Self::BlockBitOffsets => "block_bit_offsets",
            Self::ThreadBitOffsets => "thread_bit_offsets",
            Self::OutputBf16 => "output_bf16",
        })
    }
}
