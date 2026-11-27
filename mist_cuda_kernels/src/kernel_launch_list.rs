use crate::count_expression::CountExpression;
use crate::count_values::CountValues;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_launch::KernelLaunch;

#[derive(Clone, Debug)]
pub struct KernelLaunchList<TCountExpression: CountExpression> {
    pub(crate) step_capacity: TCountExpression::Values,
    pub(crate) launches: Vec<KernelLaunch<TCountExpression>>,
}

impl<TCountExpression: CountExpression> KernelLaunchList<TCountExpression> {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the step capacity the list was validated at, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn launch_all(
        &self,
        kernels: &CudaKernels,
        counts: TCountExpression::Values,
    ) -> Result<(), CudaKernelsError> {
        counts.ensure_within(self.step_capacity).and_then(|()| {
            self.launches
                .iter()
                .try_for_each(|launch| launch.resolve(counts).launch(kernels))
        })
    }
}
