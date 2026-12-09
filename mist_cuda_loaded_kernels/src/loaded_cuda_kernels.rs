use std::ffi::c_void;

use mist_cuda_driver_api::cuda_device::CudaDevice;

use crate::loadable_cuda_kernel::LoadableCudaKernel;
use crate::loaded_cuda_kernel::LoadedCudaKernel;
use crate::loaded_cuda_kernels_error::LoadedCudaKernelsError;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Debug)]
pub struct LoadedCudaKernels<TKernel> {
    kernels: Vec<LoadedCudaKernel<TKernel>>,
}

impl<TKernel: LoadableCudaKernel> LoadedCudaKernels<TKernel> {
    /// Loads every kernel of `TKernel` into the device's primary context, which releases them with itself if a later one fails.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelsError`] of a context that cannot be made current, of a module the driver does not load, of a function missing from its module, or of a dynamic shared memory size that cannot be read or allowed.
    pub fn load(device: &CudaDevice) -> Result<Self, LoadedCudaKernelsError<TKernel>> {
        device
            .make_current()
            .map_err(LoadedCudaKernelsError::ContextNotMadeCurrent)?;

        TKernel::all()
            .iter()
            .map(|&kernel| LoadedCudaKernel::load(device, kernel))
            .collect::<Result<Vec<_>, _>>()
            .map(|kernels| Self { kernels })
    }

    /// Queues one planned launch on the current context's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelsError`] of a kernel missing from the loaded kernels, of a context that cannot be made current or of a launch the driver rejects.
    pub fn launch(
        &self,
        device: &CudaDevice,
        PlannedKernelLaunch { kernel, shape }: PlannedKernelLaunch<TKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelsError<TKernel>> {
        let loaded = self
            .kernels
            .get(kernel.ordinal())
            .ok_or(LoadedCudaKernelsError::KernelAbsentFromLoadedKernels { kernel })?;

        device
            .make_current()
            .map_err(LoadedCudaKernelsError::ContextNotMadeCurrent)?;
        loaded.launch(shape, kernel_parameters)
    }

    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelsError`] of [`Self::launch`], or of a kernel that does not complete.
    pub fn launch_and_await(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<TKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelsError<TKernel>> {
        self.launch(device, planned, kernel_parameters)?;
        device
            .synchronize()
            .map_err(|source| LoadedCudaKernelsError::KernelNotCompleted {
                kernel: planned.kernel,
                source,
            })
    }

    /// Unloads every module, even after one fails to unload.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelsError`] of a context that cannot be made current, or of the first module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), LoadedCudaKernelsError<TKernel>> {
        device
            .make_current()
            .map_err(LoadedCudaKernelsError::ContextNotMadeCurrent)?;

        self.kernels
            .into_iter()
            .map(LoadedCudaKernel::unload)
            .fold(Ok(()), Result::and)
    }
}
