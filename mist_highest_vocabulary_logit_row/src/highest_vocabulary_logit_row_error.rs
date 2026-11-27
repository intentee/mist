use thiserror::Error;

#[derive(Debug, Error)]
pub enum HighestVocabularyLogitRowError {
    #[error("{byte_count} bytes of highest vocabulary logits are not whole rows")]
    BytesNotWholeRows { byte_count: usize },
}
