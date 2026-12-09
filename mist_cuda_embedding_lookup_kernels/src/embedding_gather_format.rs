use crate::embedding_lookup_buffer_argument::EmbeddingLookupBufferArgument;

#[derive(Clone, Copy, Debug)]
pub struct EmbeddingGatherFormat {
    pub embedding_element_bytes: usize,
    pub embedding_rows_argument: EmbeddingLookupBufferArgument,
    pub token_ids_argument: EmbeddingLookupBufferArgument,
    pub gathered_rows_argument: EmbeddingLookupBufferArgument,
}
