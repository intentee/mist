#[cfg(feature = "cuda")]
use mist_quantization_fidelity::quantization_fidelity::QuantizationFidelity;

#[cfg(feature = "cuda")]
use crate::loading_mist_serve_process_trial_fn::LoadingMistServeProcessTrialFn;
#[cfg(feature = "cuda")]
use crate::mist_serve_process_trial_fn::MistServeProcessTrialFn;
use crate::provisioned_checkpoint::ProvisionedCheckpoint;
#[cfg(feature = "cuda")]
use crate::served_trial_fn::ServedTrialFn;

pub enum FixtureTrial {
    Checkpoint(fn(&ProvisionedCheckpoint)),
    #[cfg(feature = "cuda")]
    Served(ServedTrialFn),
    #[cfg(feature = "cuda")]
    MistServeProcess(MistServeProcessTrialFn),
    #[cfg(feature = "cuda")]
    LoadingMistServeProcess(LoadingMistServeProcessTrialFn),
    #[cfg(feature = "cuda")]
    QuantizationFidelity(fn(&QuantizationFidelity)),
}
