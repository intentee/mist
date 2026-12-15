use std::error::Error;
use std::fmt::Debug;
use std::num::NonZeroU32;
use std::sync::Arc;

use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;
use mist_token_sampler::sampled_token_logit::SampledTokenLogit;

use crate::backend_profile::BackendProfile;
use crate::backend_step::BackendStep;
use crate::backend_step_output::BackendStepOutput;
use crate::mtp_draft_chain_output::MtpDraftChainOutput;
use crate::mtp_draft_chain_sequence::MtpDraftChainSequence;
use crate::mtp_draft_sequence::MtpDraftSequence;
use crate::speculative_verification_commit::SpeculativeVerificationCommit;

pub trait Backend: Debug {
    type Error: Error;
    type PendingStep;

    /// Commits deferred rolling-window histories (GDN conv, PLE conv, QSA tails) and any pending
    /// snapshot saves after a speculative verify step finishes.
    ///
    /// # Errors
    ///
    /// Returns the backend's error when committing deferred state fails.
    fn commit_speculative_verification(
        &mut self,
        _commits: &[SpeculativeVerificationCommit],
    ) -> Result<(), Self::Error> {
        Ok(())
    }

    /// Completes a step previously enqueued via [`Self::enqueue_step`], blocking only until its outputs are ready.
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the enqueued step fails or its outputs cannot be decoded.
    fn complete_step(
        &mut self,
        pending_step: Self::PendingStep,
    ) -> Result<BackendStepOutput, Self::Error>;

    fn embedding_row_count(&self) -> u32;

    /// Enqueues a step for execution, returning a handle to be completed via [`Self::complete_step`].
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the step cannot be validated or launched.
    fn enqueue_step(&mut self, step: &BackendStep) -> Result<Self::PendingStep, Self::Error>;

    /// Maximum number of token IDs accepted in a single [`SequenceReadout::LastNewTokenSelectedLogits`] request.
    fn max_selected_logit_columns(&self) -> usize {
        usize::MAX
    }

    /// Maximum number of speculative draft tokens this backend can draft per decode step (`0` disables MTP).
    fn max_speculative_draft_tokens(&self) -> u32 {
        0
    }

    fn profile(&self) -> BackendProfile;

    /// Executes a multi-step MTP draft chain (`d1 -> d2 -> ... -> d_K`) for unconstrained sequences,
    /// returning `Some(outputs)` where `outputs[seq_idx][depth_idx]` is the drafted token at depth
    /// `depth_idx + 1`, or `None` when the engine should execute per-depth steps via
    /// [`Self::run_mtp_draft_step`].
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the MTP chain pass cannot be validated or executed.
    fn run_mtp_draft_chain(
        &mut self,
        _sequences: &[MtpDraftChainSequence],
        _chain_depth: NonZeroU32,
    ) -> Result<Option<MtpDraftChainOutput>, Self::Error> {
        Ok(None)
    }

    /// Executes one batched MTP forward pass over `sequences`, returning one `Option<SampledTokenLogit>`
    /// per sequence (`Some` when `draft_readout` is requested, `None` for KV-sync-only entries).
    ///
    /// # Errors
    ///
    /// Returns the backend's error when the MTP pass cannot be validated or executed.
    fn run_mtp_draft_step(
        &mut self,
        sequences: &[MtpDraftSequence],
    ) -> Result<Vec<Option<SampledTokenLogit>>, Self::Error> {
        Ok(vec![None; sequences.len()])
    }

    /// # Errors
    ///
    /// Returns the backend's error when the step cannot be executed.
    fn run_step(&mut self, step: &BackendStep) -> Result<BackendStepOutput, Self::Error> {
        self.enqueue_step(step)
            .and_then(|pending_step| self.complete_step(pending_step))
    }

    fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet>;
}

#[cfg(test)]
mod tests {
    use std::io::Error as IoError;
    use std::num::NonZeroU32;
    use std::num::NonZeroU64;
    use std::sync::Arc;

    use mist_allowed_token_id_set::allowed_token_id_set::AllowedTokenIdSet;

    use super::Backend;
    use crate::backend_memory_footprint::BackendMemoryFootprint;
    use crate::backend_profile::BackendProfile;
    use crate::backend_step::BackendStep;
    use crate::backend_step_output::BackendStepOutput;
    use crate::mtp_draft_chain_sequence::MtpDraftChainSequence;
    use crate::mtp_draft_sequence::MtpDraftSequence;
    use crate::sequence_pages_source::SequencePagesSource;
    use crate::speculative_verification_commit::SpeculativeVerificationCommit;

    #[derive(Debug)]
    struct DefaultSpeculativeStub {
        vocab: Arc<AllowedTokenIdSet>,
    }

    impl Backend for DefaultSpeculativeStub {
        type Error = IoError;
        type PendingStep = BackendStepOutput;

        fn complete_step(
            &mut self,
            pending_step: Self::PendingStep,
        ) -> Result<BackendStepOutput, Self::Error> {
            Ok(pending_step)
        }

        fn embedding_row_count(&self) -> u32 {
            16
        }

        fn enqueue_step(&mut self, _step: &BackendStep) -> Result<Self::PendingStep, Self::Error> {
            Ok(BackendStepOutput {
                sequences: Vec::new(),
            })
        }

        fn profile(&self) -> BackendProfile {
            BackendProfile {
                tokens_per_kv_page: NonZeroU64::MIN,
                max_kv_pages_per_sequence: 1,
                step_token_budget: NonZeroU64::MIN,
                batch_row_capacity: 1,
                kv_pages_per_recurrent_state: 1,
                memory_footprint: BackendMemoryFootprint {
                    weights_and_workspace_bytes: 0,
                    graph_pool_bytes: 0,
                    host_pinned_memory_bytes: 0,
                    bytes_per_kv_page: NonZeroU64::MIN,
                    bytes_per_recurrent_state_slot: 0,
                    bytes_per_recurrent_state_snapshot_slot: 0,
                    recurrent_state_slot_count: 1,
                    recurrent_state_snapshot_slot_count: 0,
                },
            }
        }

        fn vocabulary_token_ids(&self) -> &Arc<AllowedTokenIdSet> {
            &self.vocab
        }
    }

    #[test]
    fn default_speculative_backend_methods_are_safe_noops() {
        let mut backend = DefaultSpeculativeStub {
            vocab: Arc::new(AllowedTokenIdSet::every_token_id_below(
                NonZeroU32::new(16).unwrap(),
            )),
        };
        assert_eq!(backend.max_selected_logit_columns(), usize::MAX);
        assert_eq!(backend.max_speculative_draft_tokens(), 0);
        let drafted = backend
            .run_mtp_draft_step(&[MtpDraftSequence {
                sequence_slot: 0,
                pages_source: SequencePagesSource::Resident,
                first_mtp_position: 0,
                token_ids: vec![1],
                commits_mtp_state: true,
                reset_speculative_tail_from_committed: false,
                draft_readout: None,
            }])
            .unwrap();
        assert_eq!(drafted, vec![None]);
        assert_eq!(
            backend
                .run_mtp_draft_chain(
                    &[MtpDraftChainSequence {
                        initial_step: MtpDraftSequence {
                            sequence_slot: 0,
                            pages_source: SequencePagesSource::Resident,
                            first_mtp_position: 0,
                            token_ids: vec![1],
                            commits_mtp_state: true,
                            reset_speculative_tail_from_committed: false,
                            draft_readout: None,
                        },
                        single_use_token_id: None,
                    }],
                    NonZeroU32::new(2).unwrap(),
                )
                .unwrap(),
            None
        );
        backend
            .commit_speculative_verification(&[SpeculativeVerificationCommit {
                sequence_slot: 0,
                confirmed_token_count: 1,
            }])
            .unwrap();
        let step = BackendStep {
            sequences: Vec::new(),
        };
        assert!(!step.has_speculative_verify());
        assert_eq!(
            backend.run_step(&step).unwrap(),
            BackendStepOutput {
                sequences: Vec::new(),
            }
        );
    }
}
