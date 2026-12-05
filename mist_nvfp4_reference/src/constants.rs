/// The smallest positive E4M3 code, the subnormal 2^-9 (OCP 8-bit Floating Point Specification 1.0, table 1), where the seeded block scale codes start, so none is zero.
pub const FIRST_SEEDED_BLOCK_SCALE_CODE: u8 = 0x01;

/// The count of seeded block-scale codes, 0x01 to 0x57: every positive E4M3 value from 2^-9 to 15 (OCP FP8 1.0, table 1). Stopping below 16 is the fixture's own choice; no measurement records it.
pub const SEEDED_BLOCK_SCALE_CODE_COUNT: u64 = 0x57;
