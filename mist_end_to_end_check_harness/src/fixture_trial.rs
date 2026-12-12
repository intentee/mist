#[cfg(feature = "cuda")]
use std::future::Future;
#[cfg(feature = "cuda")]
use std::pin::Pin;

use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_model::ServedModel;

#[cfg(feature = "cuda")]
pub type ServedTrialFn = fn(&ServedModel) -> ServedTrialFuture<'_>;

#[cfg(feature = "cuda")]
pub type ServedTrialFuture<'served> = Pin<Box<dyn Future<Output = ()> + Send + 'served>>;

pub enum FixtureTrial {
    Checkpoint(fn(&ProvisionedCheckpoint)),
    #[cfg(feature = "cuda")]
    Served(ServedTrialFn),
}
