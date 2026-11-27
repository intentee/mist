use crate::count_expression::CountExpression;
use crate::fixed_launch_shape::FixedLaunchShape;
use crate::kernel_launch::KernelLaunch;

#[derive(Clone, Copy, Debug)]
pub struct ShapedKernelLaunch<TCountExpression: CountExpression> {
    pub launch: KernelLaunch<TCountExpression>,
    pub fixed_shape: FixedLaunchShape,
}
