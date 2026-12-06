use crate::count_expression::CountExpression;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_launch::KernelLaunch;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct LaunchGeometry<TCountExpression: CountExpression> {
    pub launch_without_buffers: KernelLaunch<TCountExpression>,
    pub fixed_shape: FixedLaunchShape,
}

impl<TCountExpression: CountExpression> LaunchGeometry<TCountExpression> {
    pub fn round_planned_launch(
        &self,
        round_counts: &TCountExpression::RoundCounts,
    ) -> PlannedKernelLaunch {
        self.launch_without_buffers
            .resolve(round_counts)
            .planned_launch(self.fixed_shape)
    }
}
