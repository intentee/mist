use crate::cuda_kernels_error::CudaKernelsError;

pub trait CountValues: Copy {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of the first count above the capacity a launch sequence was validated at.
    fn ensure_within(self, capacity: Self) -> Result<(), CudaKernelsError>;
}
