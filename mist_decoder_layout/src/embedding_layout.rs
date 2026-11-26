use std::num::NonZeroU32;

use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddingLayout {
    pub tensor_name: String,
    pub row_count: NonZeroU32,
    pub width: NonZeroU32,
    pub dtype: SafetensorsDtype,
}
