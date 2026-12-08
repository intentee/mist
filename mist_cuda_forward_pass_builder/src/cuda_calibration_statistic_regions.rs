use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_projection_input_statistic_regions::CudaProjectionInputStatisticRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaCalibrationStatisticRegions {
    pub token_mixer_input: CudaProjectionInputStatisticRegions,
    pub token_mixer_output_projection_input: CudaProjectionInputStatisticRegions,
    pub gate_and_up_projection_input: CudaProjectionInputStatisticRegions,
    pub down_projection_input: CudaProjectionInputStatisticRegions,
    pub key_absolute_maximum: CudaDeviceRegion,
    pub value_absolute_maximum: CudaDeviceRegion,
}
