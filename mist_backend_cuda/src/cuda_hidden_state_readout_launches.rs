use mist_cuda_memory_layout::cuda_hidden_state_readout_regions::CudaHiddenStateReadoutRegions;

use crate::cuda_backend_error::CudaBackendError;
use crate::cuda_readout_program_launches::CudaReadoutProgramLaunches;

#[derive(Clone, Debug)]
pub enum CudaHiddenStateReadoutLaunches {
    FinalHiddenStates,
    Program(CudaReadoutProgramLaunches),
}

impl CudaHiddenStateReadoutLaunches {
    pub fn of_regions(regions: &CudaHiddenStateReadoutRegions) -> Result<Self, CudaBackendError> {
        match regions {
            CudaHiddenStateReadoutRegions::FinalHiddenStates => Ok(Self::FinalHiddenStates),
            CudaHiddenStateReadoutRegions::Program(program_regions) => {
                CudaReadoutProgramLaunches::of_regions(program_regions).map(Self::Program)
            }
        }
    }
}
