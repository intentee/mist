use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_input_statistic_regions::CudaInputStatisticRegions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaCalibrationStatisticRegions {
    pub token_mixer_input: CudaInputStatisticRegions,
    pub token_mixer_output_projection_input: CudaInputStatisticRegions,
    pub gate_and_up_projection_input: CudaInputStatisticRegions,
    pub down_projection_input: CudaInputStatisticRegions,
    pub key_absolute_maximum: CudaDeviceRegion,
    pub value_absolute_maximum: CudaDeviceRegion,
}
