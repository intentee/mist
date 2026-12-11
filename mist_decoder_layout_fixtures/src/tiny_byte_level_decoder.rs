use std::num::NonZeroU32;

use crate::synthetic_decoder_spec::SyntheticDecoderSpec;
use crate::tiny_hybrid_decoder::tiny_hybrid_decoder;

#[must_use]
pub const fn tiny_byte_level_decoder() -> SyntheticDecoderSpec {
    SyntheticDecoderSpec {
        embedding_rows: NonZeroU32::MIN.saturating_add(271),
        layer_count: NonZeroU32::MIN,
        ..tiny_hybrid_decoder()
    }
}
