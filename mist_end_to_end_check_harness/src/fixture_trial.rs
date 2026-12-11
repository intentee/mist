use crate::provisioned_checkpoint::ProvisionedCheckpoint;

pub enum FixtureTrial {
    Checkpoint(fn(&ProvisionedCheckpoint)),
}
