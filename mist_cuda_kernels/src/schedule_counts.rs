use crate::cuda_kernels_error::CudaKernelsError;

pub trait ScheduleCounts: Copy {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of the first count above the capacity a schedule was validated for.
    fn ensure_within(self, capacity: Self) -> Result<(), CudaKernelsError>;
}
