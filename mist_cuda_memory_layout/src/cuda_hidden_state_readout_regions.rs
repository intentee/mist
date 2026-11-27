use crate::cuda_readout_program_regions::CudaReadoutProgramRegions;

#[derive(Clone, Debug, PartialEq)]
pub enum CudaHiddenStateReadoutRegions {
    FinalHiddenStates,
    Program(CudaReadoutProgramRegions),
}
