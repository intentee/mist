use std::path::Path;

use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::cuda_model_server_error::CudaModelServerError;

pub struct OpenedTokenizer {
    pub tokenizer_json: TokenizerJson,
    pub model_tokenizer: ModelTokenizer,
}

impl OpenedTokenizer {
    pub fn open(tokenizer_path: &Path) -> Result<Self, CudaModelServerError> {
        TokenizerJson::read(tokenizer_path)
            .map_err(CudaModelServerError::TokenizerJsonNotReadable)
            .and_then(|tokenizer_json| {
                ModelTokenizer::new(&tokenizer_json)
                    .map_err(CudaModelServerError::TokenizerNotOpenable)
                    .map(|model_tokenizer| Self {
                        tokenizer_json,
                        model_tokenizer,
                    })
            })
    }
}
