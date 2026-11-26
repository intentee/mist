use mist_dtype::safetensors_dtype::SafetensorsDtype;

use crate::attention_heads_layout::AttentionHeadsLayout;
use crate::rotary_position_embedding_layout::RotaryPositionEmbeddingLayout;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionLayout {
    pub heads: AttentionHeadsLayout,
    pub rotary_position_embedding: RotaryPositionEmbeddingLayout,
    pub kv_cache_dtype: SafetensorsDtype,
}
