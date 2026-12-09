use mist_cuda_arena_layout::cuda_hidden_state_readout_regions::CudaHiddenStateReadoutRegions;

use crate::cuda_hidden_state_readout_launches_error::CudaHiddenStateReadoutLaunchesError;
use crate::cuda_readout_program_launches::CudaReadoutProgramLaunches;

#[derive(Clone, Debug)]
pub enum CudaHiddenStateReadoutLaunches {
    FinalHiddenStates,
    Program(Box<CudaReadoutProgramLaunches>),
}

impl CudaHiddenStateReadoutLaunches {
    /// # Errors
    ///
    /// Returns the [`CudaHiddenStateReadoutLaunchesError`] of a readout program whose launches cannot be built.
    pub fn of_regions(
        regions: &CudaHiddenStateReadoutRegions,
    ) -> Result<Self, CudaHiddenStateReadoutLaunchesError> {
        match regions {
            CudaHiddenStateReadoutRegions::FinalHiddenStates => Ok(Self::FinalHiddenStates),
            CudaHiddenStateReadoutRegions::Program(program_regions) => {
                CudaReadoutProgramLaunches::of_regions(program_regions)
                    .map(|launches| Self::Program(Box::new(launches)))
            }
        }
    }
}
