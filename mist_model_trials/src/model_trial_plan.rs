use std::convert::Infallible;
#[cfg(feature = "cuda")]
use std::future::Future;
#[cfg(feature = "cuda")]
use std::panic::AssertUnwindSafe;
#[cfg(feature = "cuda")]
use std::path::Path;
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
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::failed_trial::FailedTrial;
#[cfg(feature = "cuda")]
use crate::loading_mist_serve_process::LoadingMistServeProcess;
#[cfg(feature = "cuda")]
use crate::loading_mist_serve_process_trial_fn::LoadingMistServeProcessTrialFn;
#[cfg(feature = "cuda")]
use crate::mist_serve_process_trial_fn::MistServeProcessTrialFn;
use crate::model_trials_error::ModelTrialsError;
use crate::named_trial::NamedTrial;
use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_trial_fn::ServedTrialFn;
use crate::trial_outcome::TrialOutcome;

const TRIAL_TIME_LIMIT: Duration = Duration::from_secs(20);

pub struct ModelTrialPlan<'models> {
    pub supported_model: &'models SupportedModel,
    pub checkpoint_trials: Vec<NamedTrial<fn(&ProvisionedCheckpoint)>>,
    #[cfg(feature = "cuda")]
    pub served_trials: Vec<NamedTrial<ServedTrialFn>>,
    #[cfg(feature = "cuda")]
    pub mist_serve_process_trials: Vec<NamedTrial<MistServeProcessTrialFn>>,
    #[cfg(feature = "cuda")]
    pub loading_mist_serve_process_trials: Vec<NamedTrial<LoadingMistServeProcessTrialFn>>,
    #[cfg(feature = "cuda")]
    pub mist_binary: &'models Path,
}

impl ModelTrialPlan<'_> {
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
            self.mist_serve_process_trials
                .sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);
            self.loading_mist_serve_process_trials
                .sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);

            [
                checkpoint_failures,
                self.run_device_trials(provisioned_checkpoint.file_paths.clone())?,
            ]
            .concat()
        };

        Ok(checkpoint_failures)
    }

    pub fn served_model_id(&self) -> &'static str {
        self.supported_model.variant().served_model_id()
    }

    #[cfg(feature = "cuda")]
    async fn async_trial_outcome(trial: impl Future<Output = ()>) -> TrialOutcome {
        let started = Instant::now();

        match time::timeout(TRIAL_TIME_LIMIT, AssertUnwindSafe(trial).catch_unwind()).await {
            Ok(Ok(())) => TrialOutcome::Passed {
                elapsed: started.elapsed(),
            },
            Ok(Err(_panic_payload)) => TrialOutcome::Panicked {
                elapsed: started.elapsed(),
            },
            Err(_elapsed) => TrialOutcome::OverTimeLimit,
        }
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
        let tokenizer_json = file_paths
            .single_path_for_role(CheckpointFileRole::Tokenizer)
            .map_err(|source| ModelTrialsError::TokenizerNotExactlyOneFile {
                served_model_id,
                source,
            })
            .and_then(|tokenizer_path| {
                TokenizerJson::read(&tokenizer_path).map_err(|source| {
                    ModelTrialsError::TokenizerJsonNotRead {
                        served_model_id,
                        source,
                    }
                })
            })?;
        let tokenizer = ModelTokenizer::new(&tokenizer_json).map_err(|source| {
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
            tokenizer_json,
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
    fn run_device_trials(
        &self,
        checkpoint_file_paths: CheckpointFilePaths,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();

        Builder::new_multi_thread()
            .enable_all()
            .build()
            .map_err(|source| ModelTrialsError::RuntimeNotBuildable {
                served_model_id,
                source,
            })?
            .block_on(async {
                let served_model_failures =
                    self.run_served_model_trials(checkpoint_file_paths).await?;
                let mist_serve_process_failures = self.run_mist_serve_process_trials().await?;
                let loading_mist_serve_process_failures =
                    self.run_loading_mist_serve_process_trials().await?;

                Ok([
                    served_model_failures,
                    mist_serve_process_failures,
                    loading_mist_serve_process_failures,
                ]
                .concat())
            })
    }

    #[cfg(feature = "cuda")]
    async fn run_loading_mist_serve_process_trials(
        &self,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let mut failed_trials = Vec::new();

        for &NamedTrial { trial_name, run } in &self.loading_mist_serve_process_trials {
            let started = Instant::now();
            let loading_mist_serve_process =
                LoadingMistServeProcess::start(self.mist_binary, served_model_id).await?;

            println!(
                "{served_model_id}: {trial_name} has its mist serve process loading in {:.2?}",
                started.elapsed()
            );

            let outcome = Self::async_trial_outcome(run(loading_mist_serve_process)).await;

            failed_trials.extend(self.reported_failure(trial_name, &outcome)?);
        }

        Ok(failed_trials)
    }

    #[cfg(feature = "cuda")]
    async fn run_mist_serve_process_trials(&self) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let mut failed_trials = Vec::new();

        for &NamedTrial { trial_name, run } in &self.mist_serve_process_trials {
            let started = Instant::now();
            let mist_serve_process =
                LoadingMistServeProcess::start(self.mist_binary, served_model_id)
                    .await?
                    .serving()
                    .await?;

            println!(
                "{served_model_id}: {trial_name} has its mist serve process serving in {:.2?}",
                started.elapsed()
            );

            let outcome = Self::async_trial_outcome(run(mist_serve_process)).await;

            failed_trials.extend(self.reported_failure(trial_name, &outcome)?);
        }

        Ok(failed_trials)
    }

    #[cfg(feature = "cuda")]
    async fn run_served_model_trials(
        &self,
        checkpoint_file_paths: CheckpointFilePaths,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let started = Instant::now();
        let served_model = ServedModel::start(self.supported_model, checkpoint_file_paths)
            .await
            .map_err(|source| ModelTrialsError::ServedModelNotStarted {
                served_model_id,
                source: Box::new(source),
            })?;

        println!("{served_model_id}: served in {:.2?}", started.elapsed());

        let trial_failures = self.run_trials_against(&served_model).await;
        let shutdown = served_model.shut_down().await.map_err(|source| {
            ModelTrialsError::ServedModelNotShutDown {
                served_model_id,
                source: Box::new(source),
            }
        });

        match trial_failures {
            Ok(failed_trials) => shutdown.map(|()| failed_trials),
            Err(trials_error) => match shutdown {
                Ok(()) => Err(trials_error),
                Err(shutdown_error) => Err(ModelTrialsError::TrialsErroredAndShutdownFailed {
                    served_model_id,
                    trials_error: Box::new(trials_error),
                    shutdown_error: Box::new(shutdown_error),
                }),
            },
        }
    }

    #[cfg(feature = "cuda")]
    async fn run_trials_against(
        &self,
        served_model: &ServedModel,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let mut failed_trials = Vec::new();

        for &NamedTrial { trial_name, run } in &self.served_trials {
            let outcome = Self::async_trial_outcome(run(served_model)).await;

            failed_trials.extend(self.reported_failure(trial_name, &outcome)?);
        }

        Ok(failed_trials)
    }
}
