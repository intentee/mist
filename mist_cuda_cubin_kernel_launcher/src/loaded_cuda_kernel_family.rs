use std::ffi::c_void;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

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

    /// Waits until every kernel queued on the device has completed, naming `kernel` if one did not.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a context that cannot be made current, or of queued kernels that do not complete.
    pub fn await_kernel(
        device: &CudaDevice,
        kernel: TKernel,
    ) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        device
            .make_current()
            .map_err(LoadedCudaKernelFamilyError::ContextNotMadeCurrent)
            .and_then(|()| {
                device.synchronize().map_err(|source| {
                    LoadedCudaKernelFamilyError::KernelNotCompleted { kernel, source }
                })
            })
    }

    /// Queues one planned launch on the current context's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a kernel missing from the loaded kernels, of a context that cannot be made current or of a launch the driver rejects.
    pub fn launch(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<TKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        self.launch_on_optional_stream(device, None, planned, kernel_parameters)
    }

    /// Queues one planned launch on `stream` when `Some`, or on the default stream when `None`.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a kernel missing from the loaded kernels, of a context that cannot be made current or of a launch the driver rejects.
    pub fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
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
                    .and_then(|()| loaded.launch(device, stream, shape, kernel_parameters))
            })
    }

    /// Queues one planned launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`LoadedCudaKernelFamilyError`] of a kernel missing from the loaded kernels, of a context that cannot be made current or of a launch the driver rejects.
    pub fn launch_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        planned: PlannedKernelLaunch<TKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), LoadedCudaKernelFamilyError<TKernel>> {
        self.launch_on_optional_stream(device, Some(stream), planned, kernel_parameters)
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
