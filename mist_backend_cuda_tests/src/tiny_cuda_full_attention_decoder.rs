use std::num::NonZeroU32;

use mist_decoder_layout_fixtures::synthetic_decoder_spec::SyntheticDecoderSpec;
use mist_decoder_layout_fixtures::tiny_full_attention_decoder::tiny_full_attention_decoder;

#[must_use]
pub const fn tiny_cuda_full_attention_decoder() -> SyntheticDecoderSpec {
    SyntheticDecoderSpec {
        head_dimension: NonZeroU32::MIN.saturating_add(31),
        ..tiny_full_attention_decoder()
    }
}
