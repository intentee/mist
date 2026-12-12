use std::panic;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::mpsc;
use std::sync::mpsc::RecvTimeoutError;
use std::thread;
use std::time::Duration;
use std::time::Instant;

use mist_checkpoint_location::checkpoint_location::CheckpointLocation;
use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::failed_trial::FailedTrial;
#[cfg(feature = "cuda")]
use crate::fixture_trial::ServedTrialFn;
use crate::model_trials_error::ModelTrialsError;
use crate::named_trial::NamedTrial;
use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_model_trial_runner::ServedModelTrialRunner;
use crate::trial_outcome::TrialOutcome;

/// Per-trial time limit applied strictly after checkpoint loading/provisioning completes.
const TRIAL_TIME_LIMIT: Duration = Duration::from_secs(20);

pub struct ModelTrialPlan<'pin> {
    pub served_model_id: &'static str,
    pub repository_pin: &'pin HuggingFaceRepositoryPin,
    pub checkpoint_trials: Vec<NamedTrial<fn(&ProvisionedCheckpoint)>>,
    #[cfg(feature = "cuda")]
    pub served_trials: Vec<NamedTrial<ServedTrialFn>>,
}

impl ModelTrialPlan<'_> {
    pub const fn ensure_every_fixture_has_a_trial(&self) -> Result<(), ModelTrialsError> {
        if self.checkpoint_trials.is_empty() {
            return Err(ModelTrialsError::SupportedModelWithoutCheckpointTrial {
                served_model_id: self.served_model_id,
            });
        }

        Ok(())
    }

    pub fn run(mut self) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let provisioned_checkpoint = Arc::new(self.provisioned_checkpoint()?);

        self.checkpoint_trials
            .sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);

        let checkpoint_failures: Vec<FailedTrial> = self
            .checkpoint_trials
            .iter()
            .map(|&NamedTrial { trial_name, run }| {
                self.synchronous_trial_failure(trial_name, run, &provisioned_checkpoint)
            })
            .filter_map(Result::transpose)
            .collect::<Result<Vec<FailedTrial>, ModelTrialsError>>()?;

        #[cfg(feature = "cuda")]
        let checkpoint_failures = {
            let checkpoint = Arc::into_inner(provisioned_checkpoint).ok_or(
                ModelTrialsError::SupportedModelWithoutCheckpointTrial {
                    served_model_id: self.served_model_id,
                },
            )?;
            let served_failures = ServedModelTrialRunner {
                checkpoint,
                served_trials: self.served_trials,
            }
            .run()?;
            checkpoint_failures
                .into_iter()
                .chain(served_failures)
                .collect()
        };

        Ok(checkpoint_failures)
    }

    fn provisioned_checkpoint(&self) -> Result<ProvisionedCheckpoint, ModelTrialsError> {
        let served_model_id = self.served_model_id;
        let started = Instant::now();
        let local_files = HuggingFaceDownloader::new()
            .and_then(|downloader| downloader.download_into_cache(self.repository_pin))
            .map_err(|source| ModelTrialsError::CheckpointNotProvisioned {
                served_model_id,
                source,
            })?;
        let file_paths =
            CheckpointLocation::file_paths_of_local_checkpoint_files(vec![local_files]);
        let tokenizer = file_paths
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .map_err(|source| ModelTrialsError::TokenizerNotExactlyOneFile {
                served_model_id,
                source,
            })
            .and_then(|tokenizer_path| {
                OpenedTokenizer::open(&tokenizer_path).map_err(|source| {
                    ModelTrialsError::TokenizerNotOpened {
                        served_model_id,
                        source,
                    }
                })
            })?;

        println!(
            "{served_model_id}: provisioned in {:.2?}",
            started.elapsed()
        );

        Ok(ProvisionedCheckpoint {
            served_model_id,
            file_paths,
            tokenizer,
        })
    }

    fn reported_failure(
        &self,
        trial_name: &'static str,
        outcome: &TrialOutcome,
    ) -> Result<Option<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id;

        match *outcome {
            TrialOutcome::OverTimeLimit => Err(ModelTrialsError::TrialOverTimeLimit {
                served_model_id,
                trial_name,
                time_limit: TRIAL_TIME_LIMIT,
            }),
            TrialOutcome::Panicked { elapsed } => {
                println!("{served_model_id}: {trial_name} FAILED in {elapsed:.2?}");

                Ok(Some(FailedTrial {
                    served_model_id,
                    trial_name,
                }))
            }
            TrialOutcome::Passed { elapsed } => {
                println!("{served_model_id}: {trial_name} ok in {elapsed:.2?}");

                Ok(None)
            }
        }
    }

    fn synchronous_trial_failure<TFixture: Send + Sync + 'static>(
        &self,
        trial_name: &'static str,
        run: fn(&TFixture),
        fixture: &Arc<TFixture>,
    ) -> Result<Option<FailedTrial>, ModelTrialsError> {
        let fixture = Arc::clone(fixture);
        let (outcome_sender, outcome_receiver) = mpsc::channel();

        thread::Builder::new()
            .name(trial_name.to_owned())
            .spawn(move || {
                let started = Instant::now();
                let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
                    run(&fixture);
                }))
                .map_or_else(
                    |_panic_payload| TrialOutcome::Panicked {
                        elapsed: started.elapsed(),
                    },
                    |()| TrialOutcome::Passed {
                        elapsed: started.elapsed(),
                    },
                );

                let _: Result<(), _> = outcome_sender.send(outcome);
            })
            .map_err(|source| ModelTrialsError::TrialThreadNotSpawned { trial_name, source })?;

        let outcome = match outcome_receiver.recv_timeout(TRIAL_TIME_LIMIT) {
            Ok(outcome) => outcome,
            Err(RecvTimeoutError::Timeout) => TrialOutcome::OverTimeLimit,
            Err(RecvTimeoutError::Disconnected) => TrialOutcome::Panicked {
                elapsed: Duration::ZERO,
            },
        };

        self.reported_failure(trial_name, &outcome)
    }
}
