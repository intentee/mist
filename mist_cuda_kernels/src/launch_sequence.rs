use crate::count_expression::CountExpression;
use crate::count_values::CountValues;
use crate::cuda_kernels::CudaKernels;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::kernel_launch::KernelLaunch;

#[derive(Clone, Debug)]
pub struct LaunchSequence<TCount: CountExpression> {
    pub(crate) capacity: TCount::Counts,
    pub(crate) launches: Vec<KernelLaunch<TCount>>,
}

impl<TCount: CountExpression> LaunchSequence<TCount> {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of counts above the capacity the sequence was validated at, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn replay(
        &self,
        kernels: &CudaKernels,
        counts: TCount::Counts,
    ) -> Result<(), CudaKernelsError> {
        counts.ensure_within(self.capacity).and_then(|()| {
            self.launches
                .iter()
                .try_for_each(|launch| launch.resolve(counts).launch(kernels))
        })
    }
}
