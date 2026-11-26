use std::collections::BTreeSet;

use mist_tokenizer::model_tokenizer::ModelTokenizer;

pub struct GenerationVocabulary {
    pub model_tokenizer: ModelTokenizer,
    pub end_of_generation_token_ids: BTreeSet<u32>,
}
