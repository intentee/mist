#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EmbeddingLookupBufferArgument {
    EmbeddingRows,
    GatheredRows,
    TokenIds,
}
