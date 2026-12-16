/// Canonical Huffman code word and bit length for one BF16 exponent symbol.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Dfloat11Code {
    pub code: u16,
    pub bit_length: u8,
}
