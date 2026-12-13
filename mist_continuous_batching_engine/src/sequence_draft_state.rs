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
    pub row_allowed_token_masks: Vec<Option<Arc<AllowedTokenIdSet>>>,
    pub row_disallowed_token_ids: Vec<Arc<BTreeSet<u32>>>,
    pub pending_readout: Option<MtpDraftReadout>,
    pub stopped_drafting: bool,
    pub stopped_on_constraint_error: bool,
}

impl<TTokenConstraint: TokenConstraint> SequenceDraftState<TTokenConstraint> {
    pub fn into_verify_plan(mut self) -> Option<SpeculativeVerifyPlan> {
        if self.draft_token_ids.is_empty() {
            return None;
        }
        let MtpDraftReadout {
            allowed_token_mask: bonus_mask,
            disallowed_token_ids: bonus_disallowed,
        } = self.resolve_bonus_row_constraints()?;

        let draft_count = self.draft_token_ids.len();
        let mut verify_rows = Vec::with_capacity(draft_count.saturating_add(1));
        for (idx, ((&draft_tok, mask), disallowed)) in self
            .draft_token_ids
            .iter()
            .zip(self.row_allowed_token_masks)
            .zip(self.row_disallowed_token_ids)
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
                    self.stopped_on_constraint_error = true;
                    return None;
                }
            }
        };
        let disallowed_token_ids = Arc::clone(&self.disallowed_token_ids);
        let readout = MtpDraftReadout {
            allowed_token_mask,
            disallowed_token_ids,
        };
        self.pending_readout = Some(readout.clone());
        Some(readout)
    }

    pub fn record_draft_output(&mut self, output: Option<SampledTokenLogit>) {
        let Some((
            token_logit,
            MtpDraftReadout {
                allowed_token_mask,
                disallowed_token_ids,
            },
        )) = output.and_then(|sampled| match sampled {
            SampledTokenLogit::Sampled(logit) => {
                self.pending_readout.take().map(|pending| (logit, pending))
            }
            SampledTokenLogit::AcceptedDraft(_)
            | SampledTokenLogit::NonFinite { .. }
            | SampledTokenLogit::NoAllowedTokenId => None,
        })
        else {
            self.stopped_drafting = true;
            return;
        };
        let token_id = token_logit.token_id;
        self.draft_token_ids.push(token_id);
        self.row_allowed_token_masks.push(allowed_token_mask);
        self.row_disallowed_token_ids.push(disallowed_token_ids);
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
            self.stopped_on_constraint_error = true;
        }
    }

    fn pop_last_draft_for_bonus_constraints(&mut self) -> Option<MtpDraftReadout> {
        self.draft_token_ids
            .pop()
            .zip(self.row_allowed_token_masks.pop())
            .zip(self.row_disallowed_token_ids.pop())
            .and_then(|((_, allowed_token_mask), disallowed_token_ids)| {
                (!self.draft_token_ids.is_empty()).then_some(MtpDraftReadout {
                    allowed_token_mask,
                    disallowed_token_ids,
                })
            })
    }

    fn resolve_bonus_row_constraints(&mut self) -> Option<MtpDraftReadout> {
        if let Some(pending) = self.pending_readout.take() {
            return Some(pending);
        }
        if self.stopped_on_constraint_error {
            return self.pop_last_draft_for_bonus_constraints();
        }
        if self.stopped_drafting {
            return Some(MtpDraftReadout {
                allowed_token_mask: None,
                disallowed_token_ids: Arc::clone(&self.disallowed_token_ids),
            });
        }
        match &mut self.constraint {
            OutputConstraint::Unconstrained => Some(MtpDraftReadout {
                allowed_token_mask: None,
                disallowed_token_ids: Arc::clone(&self.disallowed_token_ids),
            }),
            OutputConstraint::Constrained { token_constraint } => {
                if let Ok(allowed) = token_constraint.compute_allowed_token_ids() {
                    Some(MtpDraftReadout {
                        allowed_token_mask: Some(Arc::new(allowed)),
                        disallowed_token_ids: Arc::clone(&self.disallowed_token_ids),
                    })
                } else {
                    self.pop_last_draft_for_bonus_constraints()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::error::Error;
    use std::fmt;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
    use mist_backend::sequence_pages_source::SequencePagesSource;
    use mist_token_constraint::grammar_capture::GrammarCapture;
    use mist_token_constraint::token_constraint::TokenConstraint;
    use mist_token_sampler::row_sampling_mode::RowSamplingMode;
    use mist_token_sampler::sampled_token_logit::SampledTokenLogit;
    use mist_token_sampler::token_logit::TokenLogit;

    use super::SequenceDraftState;
    use crate::output_constraint::OutputConstraint;

    fn build_state(
        constraint: OutputConstraint<ScriptedConstraint>,
        draft_budget: usize,
        single_use_token_ids: BTreeSet<u32>,
    ) -> SequenceDraftState<ScriptedConstraint> {
        SequenceDraftState {
            sequence_index: 0,
            sequence_slot: 0,
            pages_source: SequencePagesSource::Resident,
            base_cached_tokens: 4,
            sampling_mode: RowSamplingMode::Greedy,
            stop_token_ids: BTreeSet::from([9]),
            constraint,
            disallowed_token_ids: Arc::new(BTreeSet::from([7])),
            single_use_token_ids,
            draft_budget,
            draft_token_ids: Vec::new(),
            row_allowed_token_masks: Vec::new(),
            row_disallowed_token_ids: Vec::new(),
            pending_readout: None,
            stopped_drafting: false,
            stopped_on_constraint_error: false,
        }
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct StubConstraintError;

    impl fmt::Display for StubConstraintError {
        fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("stub constraint error")
        }
    }

    impl Error for StubConstraintError {}

    #[derive(Clone)]
    struct ScriptedConstraint {
        allowed_steps: Vec<Result<u32, StubConstraintError>>,
        fail_consume_token: Option<u32>,
        step: usize,
    }

    impl TokenConstraint for ScriptedConstraint {
        type Error = StubConstraintError;

        fn captures_after(&self, _: usize) -> Vec<GrammarCapture> {
            Vec::new()
        }

        fn compute_allowed_token_ids(&mut self) -> Result<AllowedTokenIdSet, Self::Error> {
            let idx = self.step;
            self.step = self.step.saturating_add(1);
            let bit = self
                .allowed_steps
                .get(idx)
                .cloned()
                .unwrap_or(Err(StubConstraintError))?;
            Ok(AllowedTokenIdSet {
                bit_words: vec![bit],
            })
        }

        fn consume_token_id(&mut self, token_id: u32) -> Result<(), Self::Error> {
            if self.fail_consume_token == Some(token_id) {
                Err(StubConstraintError)
            } else {
                Ok(())
            }
        }

        fn independent_copy(&self) -> Self {
            self.clone()
        }
    }

    #[test]
    fn bonus_row_reuses_popped_mask_and_disallowed_when_bonus_constraint_or_consume_fails() {
        let mut state = build_state(
            OutputConstraint::Constrained {
                token_constraint: ScriptedConstraint {
                    allowed_steps: vec![Ok(0b0010), Ok(0b0100), Err(StubConstraintError)],
                    fail_consume_token: None,
                    step: 0,
                },
            },
            2,
            BTreeSet::from([2]),
        );
        assert!(state.prepare_next_draft_readout().is_some());
        state.record_draft_output(Some(SampledTokenLogit::Sampled(TokenLogit {
            token_id: 1,
            logit: 1.0,
        })));
        assert!(state.prepare_next_draft_readout().is_some());
        state.record_draft_output(Some(SampledTokenLogit::Sampled(TokenLogit {
            token_id: 2,
            logit: 1.0,
        })));
        let plan = state.into_verify_plan().unwrap();
        assert_eq!(plan.draft_token_ids, vec![1]);
        assert_eq!(plan.verify_rows.len(), 2);
        let bonus = plan.verify_rows.get(1).unwrap();
        assert_eq!(
            bonus.allowed_token_mask.as_deref(),
            Some(&AllowedTokenIdSet {
                bit_words: vec![0b0100],
            })
        );
        assert_eq!(*bonus.disallowed_token_ids, BTreeSet::from([7]));

        let mut consume_fail = build_state(
            OutputConstraint::Constrained {
                token_constraint: ScriptedConstraint {
                    allowed_steps: vec![Ok(0b0010), Ok(0b1000)],
                    fail_consume_token: Some(2),
                    step: 0,
                },
            },
            3,
            BTreeSet::from([1]),
        );
        assert!(consume_fail.prepare_next_draft_readout().is_some());
        consume_fail.record_draft_output(Some(SampledTokenLogit::Sampled(TokenLogit {
            token_id: 1,
            logit: 1.0,
        })));
        assert!(consume_fail.prepare_next_draft_readout().is_some());
        consume_fail.record_draft_output(Some(SampledTokenLogit::Sampled(TokenLogit {
            token_id: 2,
            logit: 1.0,
        })));
        let plan = consume_fail.into_verify_plan().unwrap();
        assert_eq!(plan.draft_token_ids, vec![1]);
        let bonus = plan.verify_rows.get(1).unwrap();
        assert_eq!(
            bonus.allowed_token_mask.as_deref(),
            Some(&AllowedTokenIdSet {
                bit_words: vec![0b1000],
            })
        );
        assert_eq!(*bonus.disallowed_token_ids, BTreeSet::from([1, 7]));
    }

    #[test]
    fn bonus_row_preserves_pending_readout_when_draft_returns_none_and_disallowed_on_stop() {
        let mut early_none = build_state(
            OutputConstraint::Constrained {
                token_constraint: ScriptedConstraint {
                    allowed_steps: vec![Ok(0b0010), Ok(0b0100)],
                    fail_consume_token: None,
                    step: 0,
                },
            },
            3,
            BTreeSet::from([1]),
        );
        assert!(early_none.prepare_next_draft_readout().is_some());
        early_none.record_draft_output(Some(SampledTokenLogit::Sampled(TokenLogit {
            token_id: 1,
            logit: 1.0,
        })));
        assert!(early_none.prepare_next_draft_readout().is_some());
        early_none.record_draft_output(Some(SampledTokenLogit::NoAllowedTokenId));
        let plan = early_none.into_verify_plan().unwrap();
        assert_eq!(plan.draft_token_ids, vec![1]);
        let bonus = plan.verify_rows.get(1).unwrap();
        assert_eq!(
            bonus.allowed_token_mask.as_deref(),
            Some(&AllowedTokenIdSet {
                bit_words: vec![0b0100],
            })
        );
        assert_eq!(*bonus.disallowed_token_ids, BTreeSet::from([1, 7]));

        let mut stop_state = build_state(OutputConstraint::Unconstrained, 2, BTreeSet::new());
        assert!(stop_state.prepare_next_draft_readout().is_some());
        stop_state.record_draft_output(Some(SampledTokenLogit::Sampled(TokenLogit {
            token_id: 9,
            logit: 1.0,
        })));
        let stop_plan = stop_state.into_verify_plan().unwrap();
        assert_eq!(stop_plan.draft_token_ids, vec![9]);
        let stop_bonus = stop_plan.verify_rows.get(1).unwrap();
        assert_eq!(*stop_bonus.disallowed_token_ids, BTreeSet::from([7]));
    }
}
