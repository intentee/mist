use std::num::NonZeroU32;

#[must_use]
pub const fn tiny_tokens_per_kv_page() -> NonZeroU32 {
    NonZeroU32::MIN.saturating_add(63)
}
