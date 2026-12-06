use crate::count_expression::CountExpression;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_input_launches::DeltaRuleInputLaunches;
use crate::shaped_kernel_launch::ShapedKernelLaunch;

#[derive(Clone, Debug)]
pub enum KernelLaunchListEntry<TCountExpression: CountExpression> {
    DeltaNetInputs(Box<DeltaRuleInputLaunches<TCountExpression>>),
    Shaped(Box<ShapedKernelLaunch<TCountExpression>>),
}

impl<TCountExpression: CountExpression> KernelLaunchListEntry<TCountExpression> {
    pub fn enqueue(
        &self,
        kernels: &CudaKernels,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        match self {
            Self::DeltaNetInputs(launches) => launches.enqueue(kernels, counts),
            Self::Shaped(shaped_launch) => {
                let ShapedKernelLaunch {
                    launch,
                    fixed_shape,
                } = **shaped_launch;
                let launch = launch.resolve(counts);

                kernels.launch_kernel(&launch, launch.planned_launch(fixed_shape))
            }
        }
    }
}
