use std::num::NonZeroU32;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EmbeddingLayout {
    pub tensor_name: String,
    pub row_count: NonZeroU32,
    pub width: NonZeroU32,
}
