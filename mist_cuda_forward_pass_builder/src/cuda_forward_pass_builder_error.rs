use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_launch_list::launch_list_error::LaunchListError;

#[derive(Debug, Error)]
pub enum CudaForwardPassBuilderError {
    #[error(
        "the decay input rows after the beta input rows cannot be carved out of the token gate input region"
    )]
    DecayInputRowsNotCarvedAfterBetaInputRows(#[source] CudaDeviceRegionError),
    #[error("a decoder with gated DeltaNet layers lays out no recurrent state fragment")]
    DeltaNetDecoderWithoutRecurrentStateFragments,
    #[error("a kernel launch of the forward pass is invalid at the step capacity")]
    KernelLaunchInvalidAtStepCapacity(#[source] LaunchListError),
}
