use crate::count_expression::CountExpression;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_launch::KernelLaunch;
use crate::kernel_launch_list::KernelLaunchList;

#[derive(Clone, Debug)]
pub struct KernelLaunchListBuilder<TCountExpression: CountExpression> {
    step_capacity: TCountExpression::Values,
    launches: Vec<KernelLaunch<TCountExpression>>,
}

impl<TCountExpression: CountExpression> KernelLaunchListBuilder<TCountExpression> {
    #[must_use]
    pub const fn new(step_capacity: TCountExpression::Values) -> Self {
        Self {
            step_capacity,
            launches: Vec::new(),
        }
    }

    #[must_use]
    pub fn finish(self) -> KernelLaunchList<TCountExpression> {
        let Self {
            step_capacity,
            launches,
        } = self;

        KernelLaunchList {
            step_capacity,
            launches,
        }
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a launch whose arguments are invalid at the step capacity, which every round the list launches must fit.
    pub fn push(&mut self, launch: KernelLaunch<TCountExpression>) -> Result<(), CudaKernelsError> {
        launch
            .resolve(self.step_capacity)
            .validate()
            .map(|()| self.launches.push(launch))
    }
}
