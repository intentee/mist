use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::decision2_error::Decision2Error;
use crate::decision2_option_payload::Decision2OptionPayload;

/// The text Decision-2.0 encodes after a question's options, verbatim from `segments` in `decision2/_vendor/dev2model/decision_model.py` of `vllm-sr/Decision-2.0-Eos-0.8B@52cad37e` (line 67) and `vllm-sr/Decision-2.0-Kai-0.6B@cc7f30cd` (line 59).
const DECISION_SUFFIX: &str =
    "\n\nSelect the single option best supported by the context and instructions.\nDecision:";

#[derive(Clone, Debug)]
pub struct Decision2PromptEncoder {
    pub tokenizer: ModelTokenizer,
    pub decision_suffix_token_ids: Vec<u32>,
    pub undescribed_negative_option_token_ids: Vec<u32>,
    pub undescribed_affirmative_option_token_ids: Vec<u32>,
}

impl Decision2PromptEncoder {
    /// # Errors
    ///
    /// Returns the [`Decision2Error`] of a tokenizer that cannot encode the decision suffix or the undescribed yes-or-no options.
    pub fn new(tokenizer: ModelTokenizer) -> Result<Self, Decision2Error> {
        tokenizer
            .encode(DECISION_SUFFIX)
            .map_err(Decision2Error::FixedPromptTextNotEncodable)
            .and_then(|decision_suffix_token_ids| {
                Self::encoded_option_segment(
                    &tokenizer,
                    &Decision2OptionPayload::negative_option("No".to_owned()),
                )
                .and_then(|undescribed_negative_option_token_ids| {
                    Self::encoded_option_segment(
                        &tokenizer,
                        &Decision2OptionPayload::affirmative_option("Yes".to_owned()),
                    )
                    .map(|undescribed_affirmative_option_token_ids| Self {
                        tokenizer,
                        decision_suffix_token_ids,
                        undescribed_negative_option_token_ids,
                        undescribed_affirmative_option_token_ids,
                    })
                })
            })
    }

    fn encoded_option_segment(
        tokenizer: &ModelTokenizer,
        option_payload: &Decision2OptionPayload,
    ) -> Result<Vec<u32>, Decision2Error> {
        option_payload.segment_text().and_then(|segment_text| {
            tokenizer
                .encode(&segment_text)
                .map_err(Decision2Error::FixedPromptTextNotEncodable)
        })
    }
}
