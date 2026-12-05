/// The quiet bit of a bfloat16 NaN: the most significant of its 7 mantissa bits (IEEE 754-2019 §6.2.1, with bfloat16's 1-8-7 layout).
pub const BFLOAT16_QUIET_NAN_BIT: u16 = 1 << 6;
