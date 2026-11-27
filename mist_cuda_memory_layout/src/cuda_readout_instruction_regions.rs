use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_readout_program::readout_plane::ReadoutPlane;
use mist_readout_program::readout_plane_disposition::ReadoutPlaneDisposition;

use crate::cuda_readout_operation_regions::CudaReadoutOperationRegions;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CudaReadoutInstructionRegions {
    pub input: ReadoutPlane,
    pub input_width: NonZeroU32,
    pub operation: CudaReadoutOperationRegions,
    pub output_rows: CudaDeviceRegion,
    pub output_width: NonZeroU32,
    pub output_disposition: ReadoutPlaneDisposition,
}
