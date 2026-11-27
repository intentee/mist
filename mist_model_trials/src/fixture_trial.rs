use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_trial_fn::ServedTrialFn;
#[cfg(feature = "cuda")]
use crate::serving_process_trial_fn::ServingProcessTrialFn;

pub enum FixtureTrial {
    Checkpoint(fn(&ProvisionedCheckpoint)),
    #[cfg(feature = "cuda")]
    Served(ServedTrialFn),
    #[cfg(feature = "cuda")]
    ServingProcess(ServingProcessTrialFn),
}
