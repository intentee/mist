use mist_cuda_memory_layout::cuda_hidden_state_readout_regions::CudaHiddenStateReadoutRegions;

use crate::cuda_readout_launches_error::CudaReadoutLaunchesError;
use crate::cuda_readout_program_launches::CudaReadoutProgramLaunches;

#[derive(Clone, Debug)]
pub enum CudaHiddenStateReadoutLaunches {
    FinalHiddenStates,
    Program(CudaReadoutProgramLaunches),
}

impl CudaHiddenStateReadoutLaunches {
    /// # Errors
    ///
    /// Returns the [`CudaReadoutLaunchesError`] of a readout program whose launches cannot be built.
    pub fn of_regions(
        regions: &CudaHiddenStateReadoutRegions,
    ) -> Result<Self, CudaReadoutLaunchesError> {
        match regions {
            CudaHiddenStateReadoutRegions::FinalHiddenStates => Ok(Self::FinalHiddenStates),
            CudaHiddenStateReadoutRegions::Program(program_regions) => {
                CudaReadoutProgramLaunches::of_regions(program_regions).map(Self::Program)
            }
        }
    }
}
