use std::num::NonZeroU32;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_readout_instruction_regions::CudaReadoutInstructionRegions;

#[derive(Clone, Debug, PartialEq)]
pub struct CudaReadoutProgramRegions {
    pub final_hidden_state_rows: CudaDeviceRegion,
    pub instructions: Vec<CudaReadoutInstructionRegions>,
    pub chunk_row_capacity: NonZeroU32,
    pub returned_width: NonZeroU32,
}
