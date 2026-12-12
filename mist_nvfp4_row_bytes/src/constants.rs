use std::num::NonZeroU32;

/// E2M1 codes packed into one byte (two 4-bit codes per byte).
pub const NVFP4_ELEMENTS_PER_PACKED_BYTE: NonZeroU32 = NonZeroU32::MIN.saturating_add(1);

/// Elements covered by one NVFP4 block scale (`group_size` = 16).
pub const NVFP4_ELEMENTS_PER_BLOCK: NonZeroU32 = NonZeroU32::MIN.saturating_add(15);

/// Packed code bytes per NVFP4 block (`16 / 2 = 8`).
pub const NVFP4_PACKED_BYTES_PER_BLOCK: NonZeroU32 = NonZeroU32::MIN.saturating_add(7);
