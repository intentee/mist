use crate::launch_shape::LaunchShape;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PlannedKernelLaunch<TKernel> {
    pub kernel: TKernel,
    pub shape: LaunchShape,
}
