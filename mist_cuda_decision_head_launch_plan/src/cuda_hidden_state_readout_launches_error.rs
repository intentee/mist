use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_launch_list::launch_list_error::LaunchListError;

#[derive(Debug, Error)]
pub enum CudaHiddenStateReadoutLaunchesError {
    #[error(
        "readout instruction {instruction_index} projects the BF16 final hidden states, which the readout kernels do not take"
    )]
    AffineOfFinalHiddenStateUnsupported { instruction_index: usize },
    #[error("the readout program's chunk row capacity does not fit usize")]
    ChunkRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error(
        "readout instruction {instruction_index} reads the output of instruction {read_instruction_index}, which the program does not hold"
    )]
    InstructionReadsUnwrittenPlane {
        instruction_index: usize,
        read_instruction_index: usize,
    },
    #[error("a returned readout plane's width does not fit usize")]
    ReturnedPlaneWidthExceedsUsize(#[source] TryFromIntError),
    #[error("a readout program launch is invalid at the row capacity of a readout chunk")]
    ProgramLaunchInvalid(#[source] LaunchListError),
    #[error("the width a readout program returns does not fit usize")]
    ReturnedWidthExceedsUsize(#[source] TryFromIntError),
}
