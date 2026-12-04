/// The sign bit of an E4M3 code: its most significant bit (OCP 8-bit Floating Point Specification 1.0, section 4.2).
pub const SIGN_BIT: u8 = 0x80;

/// Stored mantissa bits of E4M3 (OCP 8-bit Floating Point Specification 1.0, table 1).
pub const MANTISSA_BITS: u32 = 3;

/// The mantissa bits of an E4M3 magnitude: its low [`MANTISSA_BITS`] bits.
pub const MANTISSA_MASK: u8 = 0x07;

/// The implicit leading significand bit of a normal E4M3 value, one place above its [`MANTISSA_BITS`].
pub const IMPLICIT_LEADING_BIT: u8 = 0x08;

/// The magnitude bits of the only E4M3 NaN, S.1111.111 (OCP 8-bit Floating Point Specification 1.0, table 1).
pub const NAN_MAGNITUDE_CODE: u8 = 0x7f;

/// The value of one significand step at exponent bits zero: 2^(1 - 7 - 3) / 2, from the E4M3 exponent bias of 7 and its 3 mantissa bits (OCP 8-bit Floating Point Specification 1.0, table 1), so that exponent bits 1 give the subnormal step 2^-9.
pub const SIGNIFICAND_UNIT_AT_EXPONENT_ZERO: f32 = 0.000_976_562_5;

/// The magnitude bits of the largest finite E4M3 value, 448 = S.1111.110 (OCP 8-bit Floating Point Specification 1.0, table 1).
pub const MAX_FINITE_MAGNITUDE_CODE: u8 = 0x7e;

/// The exponent bias of E4M3 (OCP 8-bit Floating Point Specification 1.0, table 1).
pub const EXPONENT_BIAS: u32 = 7;

/// The exponent bits of the largest E4M3 binade, 1111 (OCP 8-bit Floating Point Specification 1.0, table 1).
pub const LARGEST_BIASED_EXPONENT: u32 = 15;
