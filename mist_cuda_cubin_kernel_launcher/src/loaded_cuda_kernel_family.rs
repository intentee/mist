use std::ffi::c_void;

use mist_cuda_driver_api::cuda_device::CudaDevice;

use crate::cuda_kernel_family::CudaKernelFamily;
use crate::loaded_cuda_kernel::LoadedCudaKernel;
use crate::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use crate::planned_kernel_launch::PlannedKernelLaunch;

#[derive(Debug)]
pub struct LoadedCudaKernelFamily<TKernel> {
    kernels: Vec<LoadedCudaKernel<TKernel>>,
}

impl<TKernel: CudaKernelFamily> LoadedCudaKernelFamily<TKernel> {
    /// Loads every kernel of `TKernel` into the device's primary context, which releases them with itself if a later one fails.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a context that cannot be made current, of a module the driver does not load, of a function missing from its module, or of a dynamic shared memory size that cannot be read or allowed.
    pub fn load(device: &CudaDevice) -> Result<Self, LoadedCudaKernelFamilyError<TKernel>> {
        device
            .make_current()
            .map_err(LoadedCudaKernelFamilyError::ContextNotMadeCurrent)
            .and_then(|()| {
                TKernel::all()
                    .iter()
                    .map(|&kernel| LoadedCudaKernel::load(device, kernel))
                    .collect::<Result<Vec<_>, _>>()
            })
            .map(|kernels| Self { kernels })
    }

    /// Queues one planned launch on the current context's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a kernel missing from the loaded kernels, of a context that cannot be made current or of a launch the driver rejects.
    pub fn launch(
        &self,
        device: &CudaDevice,
        PlannedKernelLaunch { kernel, shape }: PlannedKernelLaunch<TKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        self.kernels
            .get(kernel.ordinal())
            .ok_or(LoadedCudaKernelFamilyError::KernelAbsentFromLoadedKernels { kernel })
            .and_then(|loaded| {
                device
                    .make_current()
                    .map_err(LoadedCudaKernelFamilyError::ContextNotMadeCurrent)
                    .and_then(|()| loaded.launch(shape, kernel_parameters))
            })
    }

    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of [`Self::launch`], or of a kernel that does not complete.
    pub fn launch_and_await(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<TKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        self.launch(device, planned, kernel_parameters)
            .and_then(|()| {
                device.synchronize().map_err(|source| {
                    LoadedCudaKernelFamilyError::KernelNotCompleted {
                        kernel: planned.kernel,
                        source,
                    }
                })
            })
    }

    /// Unloads every module, even after one fails to unload.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a context that cannot be made current, or of the first module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        device
            .make_current()
            .map_err(LoadedCudaKernelFamilyError::ContextNotMadeCurrent)
            .and_then(|()| {
                self.kernels
                    .into_iter()
                    .map(LoadedCudaKernel::unload)
                    .fold(Ok(()), Result::and)
            })
    }
}
