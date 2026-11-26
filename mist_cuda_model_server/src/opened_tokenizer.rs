use std::path::Path;

use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::cuda_model_server_error::CudaModelServerError;

pub struct OpenedTokenizer {
    pub tokenizer_document: TokenizerDocument,
    pub model_tokenizer: ModelTokenizer,
}

impl OpenedTokenizer {
    pub fn open(tokenizer_path: &Path) -> Result<Self, CudaModelServerError> {
        TokenizerDocument::read(tokenizer_path)
            .map_err(CudaModelServerError::TokenizerDocumentNotReadable)
            .and_then(|tokenizer_document| {
                ModelTokenizer::new(&tokenizer_document)
                    .map_err(CudaModelServerError::TokenizerNotOpenable)
                    .map(|model_tokenizer| Self {
                        tokenizer_document,
                        model_tokenizer,
                    })
            })
    }
}
