/// Number of BF16 elements decoded by one GPU thread per block.
pub const DFLOAT11_ELEMENTS_PER_THREAD: u32 = 64;
/// Number of contiguous BF16 elements processed per coalesced thread vector iteration.
pub const DFLOAT11_VECTOR_ELEMENTS: u32 = 8;
/// Number of vector iterations executed by each thread per block (`64 / 8`).
pub const DFLOAT11_VECTORS_PER_THREAD: u32 =
    DFLOAT11_ELEMENTS_PER_THREAD / DFLOAT11_VECTOR_ELEMENTS;
/// Number of threads per CUDA decompression thread block.
pub const DFLOAT11_BLOCK_THREADS: u32 = 256;
/// Number of BF16 elements covered by one decompression block (`256 * 64`).
pub const DFLOAT11_ELEMENTS_PER_BLOCK: u32 = DFLOAT11_BLOCK_THREADS * DFLOAT11_ELEMENTS_PER_THREAD;
/// Maximum canonical Huffman code length in bits (guaranteed to fit in `u16`).
pub const DFLOAT11_MAX_CODE_LENGTH_BITS: u8 = 16;
/// Bit width of the single-lookup primary exponent LUT (`2^8 = 256` entries).
pub const DFLOAT11_PRIMARY_LUT_BITS: u8 = 8;
/// Number of entries in the primary exponent LUT.
pub const DFLOAT11_PRIMARY_LUT_ENTRIES: usize = 256;
/// Number of distinct 8-bit BF16 exponent values.
pub const DFLOAT11_EXPONENT_SYMBOL_COUNT: usize = 256;
/// Number of secondary canonical code lengths (`9..=16`).
pub const DFLOAT11_SECONDARY_LENGTH_COUNT: usize = 8;
/// Packed `u32` word offset of `first_code[8]` inside the serialized GPU codebook.
pub const DFLOAT11_CODEBOOK_FIRST_CODE_WORD_OFFSET: usize = 128;
/// Packed `u32` word offset of `end_code[8]` inside the serialized GPU codebook.
pub const DFLOAT11_CODEBOOK_END_CODE_WORD_OFFSET: usize = 136;
/// Packed `u32` word offset of `symbol_offset[8]` inside the serialized GPU codebook.
pub const DFLOAT11_CODEBOOK_SYMBOL_OFFSETS_WORD_OFFSET: usize = 144;
/// Packed `u32` word offset of `ordered_symbols[256]` (64 `u32` words) inside the GPU codebook.
pub const DFLOAT11_CODEBOOK_ORDERED_SYMBOLS_WORD_OFFSET: usize = 152;
/// Total `u32` word count of a serialized GPU codebook (`128 + 8 + 8 + 8 + 64 = 216`).
pub const DFLOAT11_CODEBOOK_WORD_COUNT: usize = 216;
/// Total byte count of a serialized GPU codebook (`216 * 4 = 864`).
pub const DFLOAT11_CODEBOOK_BYTE_COUNT: usize = DFLOAT11_CODEBOOK_WORD_COUNT * size_of::<u32>();
