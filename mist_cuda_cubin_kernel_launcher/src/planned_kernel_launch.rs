use crate::grid_and_block_dimensions::GridAndBlockDimensions;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedKernelLaunch<TKernel> {
    pub kernel: TKernel,
    pub shape: GridAndBlockDimensions,
}
