/// The magnitudes of the eight E2M1 codes without their sign bit, in code order: exponent bias 1 and one mantissa bit, subnormal at exponent bits zero (OCP Microscaling Formats Specification 1.0, section 5.3 and table 5).
pub const E2M1_MAGNITUDES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

/// The sign bit of an E2M1 code: its most significant bit, S in the S.EE.M encodings of OCP Microscaling Formats Specification 1.0, table 5.
pub const E2M1_SIGN_BIT: u8 = 0x8;

/// The bits of one E2M1 code (OCP Microscaling Formats Specification 1.0, table 1).
pub const E2M1_CODE_BITS: u32 = 4;

/// The bits of one E2M1 code in a byte: its low [`E2M1_CODE_BITS`] bits.
pub const E2M1_CODE_MASK: u8 = 0xF;

/// The magnitude bits of the largest E2M1 value, 6.0 = S.11.1 (OCP Microscaling Formats Specification 1.0, table 5).
pub const E2M1_LARGEST_MAGNITUDE_CODE: u8 = 0x7;
