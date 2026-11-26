use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_trial_fn::ServedTrialFn;

pub enum FixtureTrial {
    Checkpoint(fn(&ProvisionedCheckpoint)),
    #[cfg(feature = "cuda")]
    Served(ServedTrialFn),
}
