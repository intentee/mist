use std::convert::Infallible;
#[cfg(feature = "cuda")]
use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::sync::mpsc;
use std::sync::mpsc::RecvTimeoutError;
use std::thread;
use std::time::Duration;
use std::time::Instant;

#[cfg(feature = "cuda")]
use futures_util::FutureExt;
#[cfg(feature = "cuda")]
use tokio::runtime::Builder;
#[cfg(feature = "cuda")]
use tokio::time;

use mist_checkpoint_file_paths::checkpoint_file_paths::CheckpointFilePaths;
#[cfg(feature = "cuda")]
use mist_cuda_model_server_tests::served_model::ServedModel;
use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_document::tokenizer_document::TokenizerDocument;

use crate::failed_trial::FailedTrial;
use crate::model_trials_error::ModelTrialsError;
use crate::named_trial::NamedTrial;
use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_trial_run::ServedTrialRun;
use crate::trial_outcome::TrialOutcome;

const TRIAL_TIME_LIMIT: Duration = Duration::from_secs(20);

pub struct ModelTrialPlan<'models> {
    pub supported_model: &'models SupportedModel,
    pub checkpoint_trials: Vec<NamedTrial<fn(&ProvisionedCheckpoint)>>,
    #[cfg(feature = "cuda")]
    pub served_trials: Vec<NamedTrial<ServedTrialRun>>,
}

impl<'models> ModelTrialPlan<'models> {
    pub const fn without_trials(supported_model: &'models SupportedModel) -> Self {
        Self {
            supported_model,
            checkpoint_trials: Vec::new(),
            #[cfg(feature = "cuda")]
            served_trials: Vec::new(),
        }
    }

    pub fn ensure_every_fixture_has_a_trial(&self) -> Result<(), ModelTrialsError> {
        let served_model_id = self.served_model_id();

        if self.checkpoint_trials.is_empty() {
            return Err(ModelTrialsError::SupportedModelWithoutCheckpointTrial { served_model_id });
        }
        #[cfg(feature = "cuda")]
        if self.served_trials.is_empty() {
            return Err(ModelTrialsError::SupportedModelWithoutServedTrial { served_model_id });
        }

        Ok(())
    }

    pub fn run(mut self) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let provisioned_checkpoint = Arc::new(self.provisioned_checkpoint()?);

        self.checkpoint_trials
            .sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);

        let checkpoint_failures = self
            .checkpoint_trials
            .iter()
            .map(|&NamedTrial { trial_name, run }| {
                self.checkpoint_trial_failure(trial_name, run, &provisioned_checkpoint)
            })
            .filter_map(Result::transpose)
            .collect::<Result<Vec<FailedTrial>, ModelTrialsError>>()?;

        #[cfg(feature = "cuda")]
        let checkpoint_failures = {
            self.served_trials
                .sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);

            [
                checkpoint_failures,
                self.served_trial_failures(provisioned_checkpoint.file_paths.clone())?,
            ]
            .concat()
        };

        Ok(checkpoint_failures)
    }

    pub fn served_model_id(&self) -> &'static str {
        self.supported_model.variant().served_model_id()
    }

    fn checkpoint_trial_failure(
        &self,
        trial_name: &'static str,
        run: fn(&ProvisionedCheckpoint),
        provisioned_checkpoint: &Arc<ProvisionedCheckpoint>,
    ) -> Result<Option<FailedTrial>, ModelTrialsError> {
        let trial_provisioned_checkpoint = Arc::clone(provisioned_checkpoint);
        let (finished_sender, finished_receiver) = mpsc::channel::<Infallible>();
        let started = Instant::now();
        let trial_thread = thread::Builder::new()
            .name(trial_name.to_owned())
            .spawn(move || {
                run(&trial_provisioned_checkpoint);
                drop(finished_sender);
            })
            .map_err(|source| ModelTrialsError::TrialThreadNotSpawned { trial_name, source })?;
        let outcome = match finished_receiver.recv_timeout(TRIAL_TIME_LIMIT) {
            Ok(never) => match never {},
            Err(RecvTimeoutError::Disconnected) => {
                let elapsed = started.elapsed();

                if trial_thread.join().is_ok() {
                    TrialOutcome::Passed { elapsed }
                } else {
                    TrialOutcome::Panicked { elapsed }
                }
            }
            Err(RecvTimeoutError::Timeout) => TrialOutcome::OverTimeLimit,
        };

        self.reported_failure(trial_name, &outcome)
    }

    fn provisioned_checkpoint(&self) -> Result<ProvisionedCheckpoint, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let started = Instant::now();
        let file_paths = self
            .supported_model
            .variant()
            .checkpoint_pins()
            .iter()
            .map(|checkpoint_pin| {
                HuggingFaceDownloader::default().download_into_cache(checkpoint_pin)
            })
            .collect::<Result<Vec<LocalCheckpointFiles>, HuggingFaceDownloadError>>()
            .map(CheckpointFilePaths::from)
            .map_err(|source| ModelTrialsError::CheckpointNotProvisioned {
                served_model_id,
                source,
            })?;
        let tokenizer_document = file_paths
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .map_err(|source| ModelTrialsError::TokenizerNotSingleFile {
                served_model_id,
                source,
            })
            .and_then(|tokenizer_path| {
                TokenizerDocument::read(&tokenizer_path).map_err(|source| {
                    ModelTrialsError::TokenizerDocumentNotRead {
                        served_model_id,
                        source,
                    }
                })
            })?;
        let tokenizer = ModelTokenizer::new(&tokenizer_document).map_err(|source| {
            ModelTrialsError::TokenizerNotOpened {
                served_model_id,
                source,
            }
        })?;

        println!(
            "{served_model_id}: provisioned in {:.2?}",
            started.elapsed()
        );

        Ok(ProvisionedCheckpoint {
            served_model_id,
            file_paths,
            tokenizer_document,
            tokenizer,
        })
    }

    fn reported_failure(
        &self,
        trial_name: &'static str,
        outcome: &TrialOutcome,
    ) -> Result<Option<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();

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

    #[cfg(feature = "cuda")]
    fn served_trial_failures(
        &self,
        checkpoint_file_paths: CheckpointFilePaths,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let runtime = Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|source| ModelTrialsError::RuntimeNotBuilt {
                served_model_id,
                source,
            })?;

        runtime.block_on(async {
            let started = Instant::now();
            let served_model = ServedModel::start(self.supported_model, checkpoint_file_paths)
                .await
                .map_err(|source| ModelTrialsError::ServedModelNotStarted {
                    served_model_id,
                    source: Box::new(source),
                })?;
            let mut failed_trials = Vec::new();

            println!("{served_model_id}: served in {:.2?}", started.elapsed());

            for &NamedTrial { trial_name, run } in &self.served_trials {
                let started = Instant::now();
                let outcome = match time::timeout(
                    TRIAL_TIME_LIMIT,
                    AssertUnwindSafe(run(&served_model)).catch_unwind(),
                )
                .await
                {
                    Ok(Ok(())) => TrialOutcome::Passed {
                        elapsed: started.elapsed(),
                    },
                    Ok(Err(_panic_payload)) => TrialOutcome::Panicked {
                        elapsed: started.elapsed(),
                    },
                    Err(_elapsed) => TrialOutcome::OverTimeLimit,
                };

                failed_trials.extend(self.reported_failure(trial_name, &outcome)?);
            }

            served_model.shut_down().await.map_err(|source| {
                ModelTrialsError::ServedModelNotShutDown {
                    served_model_id,
                    source: Box::new(source),
                }
            })?;

            Ok(failed_trials)
        })
    }
}
