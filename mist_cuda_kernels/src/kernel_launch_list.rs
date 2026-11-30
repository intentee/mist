use crate::count_expression::CountExpression;
use crate::counts::Counts;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::shaped_kernel_launch::ShapedKernelLaunch;

#[derive(Clone, Debug)]
pub struct KernelLaunchList<TCountExpression: CountExpression> {
    pub(crate) step_capacity: TCountExpression::Counts,
    pub(crate) launches: Vec<ShapedKernelLaunch<TCountExpression>>,
}

impl<TCountExpression: CountExpression> KernelLaunchList<TCountExpression> {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the step capacity the list was validated at, of a context that cannot be made current, or of a kernel that cannot be launched. The launches are only queued: [`CudaKernels::await_queued_kernels`] waits for them.
    pub fn enqueue_all(
        &self,
        kernels: &CudaKernels,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        counts.ensure_within(self.step_capacity).and_then(|()| {
            self.launches.iter().try_for_each(
                |&ShapedKernelLaunch {
                     launch,
                     fixed_shape,
                 }| {
                    let launch = launch.resolve(counts);

                    kernels.launch_kernel(
                        &launch,
                        launch.planned_launch(fixed_shape, kernels.resident_thread_capacity()),
                    )
                },
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the step capacity the list was validated at, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn launch_all_and_await(
        &self,
        kernels: &CudaKernels,
        counts: TCountExpression::Counts,
    ) -> Result<(), CudaKernelsError> {
        self.enqueue_all(kernels, counts)
            .and_then(|()| kernels.await_queued_kernels())
    }
}
