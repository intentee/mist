use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;

#[derive(Debug, Error)]
pub enum CudaForwardPassBuilderError {
    #[error(
        "calibration statistics need the BF16 rows of every projection input, but an NVFP4 down projection reads its input quantized"
    )]
    CalibrationStatisticsUnsupportedAtNvfp4DownProjectionInput,
    #[error(
        "calibration statistics of a mixture of experts are not collected: its experts read token rows grouped by expert"
    )]
    CalibrationStatisticsUnsupportedForMixtureOfExperts,
    #[error(
        "the decay input rows after the beta input rows cannot be carved out of the token gate input region"
    )]
    DecayInputRowsNotCarvedAfterBetaInputRows(#[source] CudaDeviceRegionError),
    #[error("a decoder with gated DeltaNet layers lays out no recurrent state fragment")]
    DeltaNetDecoderWithoutRecurrentStateFragments,
    #[error("a kernel launch of the forward pass is invalid at the step capacity")]
    KernelLaunchInvalidAtStepCapacity(#[source] CudaKernelsError),
    #[error("the recurrent state fragments of one sequence cannot be numbered with u32")]
    RecurrentStateFragmentCountExceedsU32(#[source] TryFromIntError),
}
