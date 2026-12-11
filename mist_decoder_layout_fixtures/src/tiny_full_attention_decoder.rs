use std::num::NonZeroU32;

use crate::synthetic_decoder_spec::SyntheticDecoderSpec;
use crate::tiny_hybrid_decoder::tiny_hybrid_decoder;

#[must_use]
pub const fn tiny_full_attention_decoder() -> SyntheticDecoderSpec {
    SyntheticDecoderSpec {
        layer_count: NonZeroU32::MIN.saturating_add(1),
        full_attention_only: true,
        rotated_dimensions_per_head: NonZeroU32::MIN.saturating_add(3),
        ..tiny_hybrid_decoder()
    }
}
