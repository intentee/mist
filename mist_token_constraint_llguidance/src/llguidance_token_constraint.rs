use std::error::Error as StdError;

use llguidance::Matcher;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_constraint::grammar_capture::GrammarCapture;
use mist_token_constraint::token_constraint::TokenConstraint;

use crate::llguidance_token_constraint_error::LlguidanceTokenConstraintError;

pub struct LlguidanceTokenConstraint {
    pub(crate) matcher: Matcher,
}

impl TokenConstraint for LlguidanceTokenConstraint {
    type Error = LlguidanceTokenConstraintError;

    fn captures_after(&self, captured_count: usize) -> Vec<GrammarCapture> {
        self.matcher
            .captures()
            .iter()
            .skip(captured_count)
            .map(|(name, value)| GrammarCapture {
                name: name.clone(),
                value: value.clone(),
            })
            .collect()
    }

    fn compute_allowed_token_ids(&mut self) -> Result<AllowedTokenIdSet, Self::Error> {
        self.matcher
            .compute_mask_or_eos()
            .map(|mask| AllowedTokenIdSet {
                bit_words: mask.as_slice().to_vec(),
            })
            .map_err(Box::<dyn StdError + Send + Sync>::from)
            .map_err(LlguidanceTokenConstraintError::AllowedTokenIdsComputationFailed)
    }

    fn consume_token_id(&mut self, token_id: u32) -> Result<(), Self::Error> {
        self.matcher.consume_token(token_id).map_err(|source| {
            LlguidanceTokenConstraintError::TokenIdRejected {
                token_id,
                source: source.into(),
            }
        })
    }

    fn independent_copy(&self) -> Self {
        Self {
            matcher: self.matcher.deep_clone(),
        }
    }
}
