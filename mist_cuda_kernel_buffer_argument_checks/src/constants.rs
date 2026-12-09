use std::num::NonZeroU32;

/// Bytes of a `uint4`, the widest word one global memory instruction reads or writes (CUDA C++ Programming Guide, "Device Memory Accesses"): scalar staging measured 2–5× slower than 16-byte vector accesses (commit `025dd4c`; TODO.md, "256-column chunks staged with 16-byte vector loads").
pub const VECTOR_ACCESS_BYTES: u16 = 16;
/// [`VECTOR_ACCESS_BYTES`] over the two bytes of a BF16.
pub const BF16_ELEMENTS_PER_VECTOR_ACCESS: NonZeroU32 =
    NonZeroU32::MIN.saturating_add((VECTOR_ACCESS_BYTES.div_euclid(2) as u32).saturating_sub(1));
