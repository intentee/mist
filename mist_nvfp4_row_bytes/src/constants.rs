use std::num::NonZeroU32;

pub const NVFP4_ELEMENTS_PER_PACKED_BYTE: NonZeroU32 = NonZeroU32::MIN.saturating_add(1);

pub const NVFP4_ELEMENTS_PER_BLOCK: NonZeroU32 = NonZeroU32::MIN.saturating_add(15);
