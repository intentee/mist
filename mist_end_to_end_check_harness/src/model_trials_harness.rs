use mist_huggingface_pinned_repository::huggingface_repository_pin::HuggingFaceRepositoryPin;

use crate::fixture_trial::FixtureTrial;
use crate::model_trial::ModelTrial;
use crate::model_trial_plan::ModelTrialPlan;
use crate::model_trials_error::ModelTrialsError;
use crate::named_trial::NamedTrial;

pub struct ModelTrialsHarness {
    pub served_model_id: &'static str,
    pub repository_pin: HuggingFaceRepositoryPin,
}

impl ModelTrialsHarness {
    /// # Errors
    ///
    /// Returns the [`ModelTrialsError`] when no trial is registered, the checkpoint cannot be provisioned, a trial exceeds its time limit, or any trial fails.
    pub fn run<'trials>(
        &self,
        model_trials: impl IntoIterator<Item = &'trials ModelTrial>,
    ) -> Result<(), ModelTrialsError> {
        let mut plan = ModelTrialPlan {
            served_model_id: self.served_model_id,
            repository_pin: &self.repository_pin,
            checkpoint_trials: Vec::new(),
            #[cfg(feature = "cuda")]
            served_trials: Vec::new(),
        };

        for ModelTrial {
            trial_name,
            fixture_trial,
        } in model_trials
        {
            match *fixture_trial {
                FixtureTrial::Checkpoint(run) => {
                    plan.checkpoint_trials.push(NamedTrial { trial_name, run });
                }
                #[cfg(feature = "cuda")]
                FixtureTrial::Served(run) => {
                    plan.served_trials.push(NamedTrial { trial_name, run });
                }
            }
        }

        plan.ensure_every_fixture_has_a_trial()?;

        let failed_trials = plan.run()?;

        if failed_trials.is_empty() {
            Ok(())
        } else {
            Err(ModelTrialsError::TrialsFailed { failed_trials })
        }
    }
}
