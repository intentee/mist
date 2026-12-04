#[cfg(feature = "cuda")]
use std::path::Path;

use mist_supported_models::supported_models::SupportedModels;

use crate::failed_trial::FailedTrial;
use crate::fixture_trial::FixtureTrial;
use crate::model_trial::ModelTrial;
use crate::model_trial_plan::ModelTrialPlan;
use crate::model_trials_error::ModelTrialsError;
use crate::named_trial::NamedTrial;

pub struct ModelTrialsHarness {
    pub supported_models: SupportedModels,
    #[cfg(feature = "cuda")]
    pub mist_binary: &'static Path,
    #[cfg(feature = "cuda")]
    pub temporary_directory: &'static Path,
}

impl ModelTrialsHarness {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] of a trial naming an unsupported model, a supported model without a trial of every fixture, a model that cannot be provisioned or served, a trial over its time limit, or failed trials.
    pub fn run<'trials>(
        &self,
        model_trials: impl IntoIterator<Item = &'trials ModelTrial>,
    ) -> Result<(), ModelTrialsError> {
        let mut plans = self
            .supported_models
            .models
            .iter()
            .map(|supported_model| ModelTrialPlan {
                supported_model,
                checkpoint_trials: Vec::new(),
                #[cfg(feature = "cuda")]
                served_trials: Vec::new(),
                #[cfg(feature = "cuda")]
                mist_serve_process_trials: Vec::new(),
                #[cfg(feature = "cuda")]
                loading_mist_serve_process_trials: Vec::new(),
                #[cfg(feature = "cuda")]
                quantization_fidelity_trials: Vec::new(),
                #[cfg(feature = "cuda")]
                mist_binary: self.mist_binary,
                #[cfg(feature = "cuda")]
                temporary_directory: self.temporary_directory,
            })
            .collect::<Vec<ModelTrialPlan>>();

        for ModelTrial {
            trial_name,
            served_model_id,
            fixture_trial,
        } in model_trials
        {
            let served_model_id = served_model_id();
            let plan = plans
                .iter_mut()
                .find(|plan| plan.served_model_id() == served_model_id)
                .ok_or(ModelTrialsError::ModelNotSupported {
                    trial_name,
                    served_model_id,
                })?;

            match *fixture_trial {
                FixtureTrial::Checkpoint(run) => {
                    plan.checkpoint_trials.push(NamedTrial { trial_name, run });
                }
                #[cfg(feature = "cuda")]
                FixtureTrial::Served(run) => {
                    plan.served_trials.push(NamedTrial { trial_name, run });
                }
                #[cfg(feature = "cuda")]
                FixtureTrial::MistServeProcess(run) => {
                    plan.mist_serve_process_trials
                        .push(NamedTrial { trial_name, run });
                }
                #[cfg(feature = "cuda")]
                FixtureTrial::LoadingMistServeProcess(run) => {
                    plan.loading_mist_serve_process_trials
                        .push(NamedTrial { trial_name, run });
                }
                #[cfg(feature = "cuda")]
                FixtureTrial::QuantizationFidelity(run) => {
                    plan.quantization_fidelity_trials
                        .push(NamedTrial { trial_name, run });
                }
            }
        }

        plans
            .iter()
            .try_for_each(ModelTrialPlan::ensure_every_fixture_has_a_trial)?;

        let failed_trials = plans
            .into_iter()
            .map(ModelTrialPlan::run)
            .collect::<Result<Vec<Vec<FailedTrial>>, ModelTrialsError>>()?
            .concat();

        if failed_trials.is_empty() {
            Ok(())
        } else {
            Err(ModelTrialsError::TrialsFailed { failed_trials })
        }
    }
}
