use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::decision2_error::Decision2Error;

const DECISION_SUFFIX: &str =
    "\n\nSelect the single option best supported by the context and instructions.\nDecision:";

#[derive(Clone, Debug)]
pub struct Decision2PromptEncoder {
    pub tokenizer: ModelTokenizer,
    pub decision_suffix_token_ids: Vec<u32>,
}

impl Decision2PromptEncoder {
    /// # Errors
    ///
    /// Returns [`Decision2Error::TextNotEncodable`] when the tokenizer cannot encode the decision suffix.
    pub fn new(tokenizer: ModelTokenizer) -> Result<Self, Decision2Error> {
        tokenizer
            .encode(DECISION_SUFFIX)
            .map_err(Decision2Error::TextNotEncodable)
            .map(|decision_suffix_token_ids| Self {
                tokenizer,
                decision_suffix_token_ids,
            })
    }
}
