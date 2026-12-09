#[cfg(feature = "cuda")]
use std::future::Future;
#[cfg(feature = "cuda")]
use std::panic::AssertUnwindSafe;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use std::time::Instant;

#[cfg(feature = "cuda")]
use futures_util::FutureExt;
#[cfg(feature = "cuda")]
use tokio::runtime::Builder;
#[cfg(feature = "cuda")]
use tokio::time;

use mist_checkpoint_location::checkpoint_location::CheckpointLocation;
#[cfg(feature = "cuda")]
use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
#[cfg(feature = "cuda")]
use mist_cuda_catalogued_model_http_server_tests::served_model::ServedModel;
use mist_huggingface_download::huggingface_download_error::HuggingFaceDownloadError;
use mist_huggingface_download::huggingface_downloader::HuggingFaceDownloader;
use mist_huggingface_hub_client::local_checkpoint_files::LocalCheckpointFiles;
use mist_huggingface_pinned_repository::checkpoint_file_role::CheckpointFileRole;
#[cfg(feature = "cuda")]
use mist_quantization_fidelity::quantization_fidelity::QuantizationFidelity;
#[cfg(feature = "cuda")]
use mist_resolved_checkpoint_files::checkpoint_file_paths::CheckpointFilePaths;
use mist_supported_models::supported_model::SupportedModel;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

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
use crate::quantized_trial_checkpoint::QuantizedTrialCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_trial_fn::ServedTrialFn;
use crate::trial_outcome::TrialOutcome;

/// The time limit `heisenberg test` gives every test (`TEST_TIME_LIMIT` of Heisenberg's `heisenberg_test_run`), which the model trials, run outside it, apply to each trial themselves: Heisenberg forbids per-test overrides, so a trial run under it would time its model load.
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
    pub quantization_fidelity_trials: Vec<NamedTrial<fn(&QuantizationFidelity)>>,
    #[cfg(feature = "cuda")]
    pub mist_binary: &'models Path,
    #[cfg(feature = "cuda")]
    pub temporary_directory: &'models Path,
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
        #[cfg(feature = "cuda")]
        if matches!(
            self.supported_model.variant().checkpoint(),
            ModelCheckpoint::Quantized(_)
        ) && self.quantization_fidelity_trials.is_empty()
        {
            return Err(
                ModelTrialsError::QuantizedModelWithoutQuantizationFidelityTrial {
                    served_model_id,
                },
            );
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
                self.synchronous_trial_failure(trial_name, run, &provisioned_checkpoint)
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
            self.quantization_fidelity_trials
                .sort_by_key(|&NamedTrial { trial_name, .. }| trial_name);

            [
                checkpoint_failures,
                Arc::into_inner(provisioned_checkpoint)
                    .ok_or(ModelTrialsError::ProvisionedCheckpointStillShared {
                        served_model_id: self.served_model_id(),
                    })
                    .and_then(|provisioned_checkpoint| {
                        self.run_device_trials(provisioned_checkpoint)
                    })?,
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

    fn provisioned_checkpoint(&self) -> Result<ProvisionedCheckpoint, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let started = Instant::now();
        let file_paths = HuggingFaceDownloader::new()
            .and_then(|downloader| {
                self.supported_model
                    .variant()
                    .checkpoint()
                    .pins_to_download()
                    .iter()
                    .map(|repository_pin| downloader.download_into_cache(repository_pin))
                    .collect::<Result<Vec<LocalCheckpointFiles>, HuggingFaceDownloadError>>()
            })
            .map(CheckpointLocation::file_paths_of_local_checkpoint_files)
            .map_err(|source| ModelTrialsError::CheckpointNotProvisioned {
                served_model_id,
                source,
            })?;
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

    #[cfg(feature = "cuda")]
    fn quantization_fidelity_trial_failures(
        &self,
        fidelity: QuantizationFidelity,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let fixture = Arc::new(fidelity);

        self.quantization_fidelity_trials
            .iter()
            .map(|&NamedTrial { trial_name, run }| {
                self.synchronous_trial_failure(trial_name, run, &fixture)
            })
            .filter_map(Result::transpose)
            .collect()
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
        ProvisionedCheckpoint {
            file_paths,
            tokenizer,
            ..
        }: ProvisionedCheckpoint,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();

        match self.supported_model.variant().checkpoint() {
            ModelCheckpoint::Published(_) => self.run_device_trials_on(file_paths, tokenizer),
            ModelCheckpoint::Quantized(_) => QuantizedTrialCheckpoint::written(
                self.supported_model,
                &file_paths,
                &tokenizer.model_tokenizer,
                self.temporary_directory,
            )
            .and_then(|quantized| {
                let trial_failures = self
                    .quantization_fidelity_trial_failures(quantized.checkpoint.fidelity)
                    .and_then(|fidelity_failures| {
                        self.run_device_trials_on(
                            quantized.checkpoint.file_paths.clone(),
                            tokenizer,
                        )
                        .map(|device_failures| [fidelity_failures, device_failures].concat())
                    });
                let removal = quantized.removed(served_model_id);

                match trial_failures {
                    Ok(failed_trials) => removal.map(|()| failed_trials),
                    Err(trials_error) => match removal {
                        Ok(()) => Err(trials_error),
                        Err(removal_error) => Err(
                            ModelTrialsError::TrialsErroredAndQuantizedCheckpointNotRemoved {
                                served_model_id,
                                trials_error: Box::new(trials_error),
                                removal_error: Box::new(removal_error),
                            },
                        ),
                    },
                }
            }),
        }
    }

    #[cfg(feature = "cuda")]
    fn run_device_trials_on(
        &self,
        checkpoint_file_paths: CheckpointFilePaths,
        tokenizer: OpenedTokenizer,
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
                    Box::pin(self.run_served_model_trials(checkpoint_file_paths, tokenizer))
                        .await?;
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
        tokenizer: OpenedTokenizer,
    ) -> Result<Vec<FailedTrial>, ModelTrialsError> {
        let served_model_id = self.served_model_id();
        let started = Instant::now();
        let served_model =
            ServedModel::start(self.supported_model, checkpoint_file_paths, tokenizer)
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

    fn synchronous_trial_failure<TFixture: Send + Sync + 'static>(
        &self,
        trial_name: &'static str,
        run: fn(&TFixture),
        fixture: &Arc<TFixture>,
    ) -> Result<Option<FailedTrial>, ModelTrialsError> {
        let trial_fixture = Arc::clone(fixture);
        let started = Instant::now();
        let trial_thread = thread::Builder::new()
            .name(trial_name.to_owned())
            .spawn(move || run(&trial_fixture))
            .map_err(|source| ModelTrialsError::TrialThreadNotSpawned { trial_name, source })?;
        let joined = trial_thread.join();
        let elapsed = started.elapsed();
        let outcome = if joined.is_err() {
            TrialOutcome::Panicked { elapsed }
        } else if elapsed > TRIAL_TIME_LIMIT {
            TrialOutcome::OverTimeLimit
        } else {
            TrialOutcome::Passed { elapsed }
        };

        self.reported_failure(trial_name, &outcome)
    }
}
