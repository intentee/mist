/// Decoded BF16 exponent symbol and consumed bit length from a 16-bit prefix peek.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodedDfloat11Symbol {
    pub symbol: u8,
    pub bit_length: u8,
}
