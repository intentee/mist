use std::collections::BTreeSet;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_backend::mtp_draft_readout::MtpDraftReadout;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::speculative_verify_row::SpeculativeVerifyRow;
use mist_token_constraint::token_constraint::TokenConstraint;
use mist_token_sampler::row_sampling_mode::RowSamplingMode;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;

use crate::output_constraint::OutputConstraint;
use crate::speculative_verify_plan::SpeculativeVerifyPlan;

pub struct SequenceDraftState<TTokenConstraint: TokenConstraint> {
    pub sequence_index: usize,
    pub sequence_slot: u32,
    pub pages_source: SequencePagesSource,
    pub base_cached_tokens: u32,
    pub sampling_mode: RowSamplingMode,
    pub stop_token_ids: BTreeSet<u32>,
    pub constraint: OutputConstraint<TTokenConstraint>,
    pub disallowed_token_ids: Arc<BTreeSet<u32>>,
    pub single_use_token_ids: BTreeSet<u32>,
    pub draft_budget: usize,
    pub draft_token_ids: Vec<u32>,
    pub row_masks: Vec<Option<Arc<AllowedTokenIdSet>>>,
    pub row_disalloweds: Vec<Arc<BTreeSet<u32>>>,
    pub stopped_drafting: bool,
}

impl<TTokenConstraint: TokenConstraint> SequenceDraftState<TTokenConstraint> {
    pub fn into_verify_plan(mut self) -> Option<SpeculativeVerifyPlan> {
        if self.draft_token_ids.is_empty() {
            return None;
        }
        let bonus_mask = if self.stopped_drafting {
            None
        } else {
            match &mut self.constraint {
                OutputConstraint::Unconstrained => None,
                OutputConstraint::Constrained { token_constraint } => {
                    if let Ok(allowed) = token_constraint.compute_allowed_token_ids() {
                        Some(Arc::new(allowed))
                    } else {
                        let _: Option<u32> = self.draft_token_ids.pop();
                        let _: Option<Option<Arc<AllowedTokenIdSet>>> = self.row_masks.pop();
                        let _: Option<Arc<BTreeSet<u32>>> = self.row_disalloweds.pop();
                        if self.draft_token_ids.is_empty() {
                            return None;
                        }
                        None
                    }
                }
            }
        };
        let bonus_disallowed = if self.stopped_drafting {
            Arc::new(BTreeSet::new())
        } else {
            Arc::clone(&self.disallowed_token_ids)
        };

        let draft_count = self.draft_token_ids.len();
        let mut verify_rows = Vec::with_capacity(draft_count.saturating_add(1));
        for (idx, ((&draft_tok, mask), disallowed)) in self
            .draft_token_ids
            .iter()
            .zip(self.row_masks)
            .zip(self.row_disalloweds)
            .enumerate()
        {
            let offset_u32 = u32::try_from(idx).unwrap_or(0);
            verify_rows.push(SpeculativeVerifyRow {
                sampling: self.sampling_mode,
                allowed_token_mask: mask,
                disallowed_token_ids: disallowed,
                sequence_position: self
                    .base_cached_tokens
                    .saturating_add(1)
                    .saturating_add(offset_u32),
                draft_token_id: Some(draft_tok),
            });
        }
        let bonus_offset = u32::try_from(draft_count).unwrap_or(0);
        verify_rows.push(SpeculativeVerifyRow {
            sampling: self.sampling_mode,
            allowed_token_mask: bonus_mask,
            disallowed_token_ids: bonus_disallowed,
            sequence_position: self
                .base_cached_tokens
                .saturating_add(1)
                .saturating_add(bonus_offset),
            draft_token_id: None,
        });

        Some(SpeculativeVerifyPlan {
            draft_token_ids: self.draft_token_ids,
            verify_rows,
        })
    }

    pub fn prepare_next_draft_readout(&mut self) -> Option<MtpDraftReadout> {
        if self.stopped_drafting || self.draft_token_ids.len() >= self.draft_budget {
            return None;
        }
        let allowed_token_mask = match &mut self.constraint {
            OutputConstraint::Unconstrained => None,
            OutputConstraint::Constrained { token_constraint } => {
                if let Ok(allowed) = token_constraint.compute_allowed_token_ids() {
                    Some(Arc::new(allowed))
                } else {
                    self.stopped_drafting = true;
                    return None;
                }
            }
        };
        let disallowed_token_ids = Arc::clone(&self.disallowed_token_ids);
        self.row_masks
            .push(allowed_token_mask.as_ref().map(Arc::clone));
        self.row_disalloweds.push(Arc::clone(&disallowed_token_ids));
        Some(MtpDraftReadout {
            allowed_token_mask,
            disallowed_token_ids,
        })
    }

    pub fn record_draft_output(&mut self, output: Option<SampledTokenLogit>) {
        let Some(SampledTokenLogit::Sampled(token_logit)) = output else {
            self.stopped_drafting = true;
            return;
        };
        let token_id = token_logit.token_id;
        self.draft_token_ids.push(token_id);
        if self.stop_token_ids.contains(&token_id) {
            self.stopped_drafting = true;
            return;
        }
        if self.single_use_token_ids.remove(&token_id) {
            Arc::make_mut(&mut self.disallowed_token_ids).insert(token_id);
        }
        if let OutputConstraint::Constrained { token_constraint } = &mut self.constraint
            && token_constraint.consume_token_id(token_id).is_err()
        {
            self.stopped_drafting = true;
        }
    }
}
