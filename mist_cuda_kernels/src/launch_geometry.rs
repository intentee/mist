use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;

use crate::cuda_kernel::CudaKernel;
use crate::kernel_launch::KernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct LaunchGeometry<TCountExpression: CountExpression> {
    pub launch_without_buffers: KernelLaunch<TCountExpression>,
    pub fixed_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> LaunchGeometry<TCountExpression> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch<CudaKernel> {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}
