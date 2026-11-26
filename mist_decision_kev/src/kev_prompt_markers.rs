use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::kev_error::KevError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KevPromptMarkers {
    pub state_start: u32,
    pub question_start: u32,
    pub option_start: u32,
    pub option_end: u32,
    pub decision_point: u32,
}

impl KevPromptMarkers {
    /// # Errors
    ///
    /// Returns [`KevError::PromptMarkerNotInVocabulary`] when a marker is not one token of the tokenizer's vocabulary.
    pub fn from_tokenizer(tokenizer: &ModelTokenizer) -> Result<Self, KevError> {
        let marker_token_id = |marker: &str| {
            tokenizer
                .token_id(marker)
                .map_err(|source| KevError::PromptMarkerNotInVocabulary {
                    marker: marker.to_owned(),
                    source,
                })
        };

        marker_token_id("<|fim_prefix|>").and_then(|state_start| {
            marker_token_id("<|fim_middle|>").and_then(|question_start| {
                marker_token_id("<|box_start|>").and_then(|option_start| {
                    marker_token_id("<|box_end|>").and_then(|option_end| {
                        marker_token_id("<|fim_suffix|>").map(|decision_point| Self {
                            state_start,
                            question_start,
                            option_start,
                            option_end,
                            decision_point,
                        })
                    })
                })
            })
        })
    }
}
