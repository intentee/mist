use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::embedding_lookup_kernel::EmbeddingLookupKernel;
use crate::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use crate::embedding_lookup_launch::EmbeddingLookupLaunch;
use crate::gather_embedding_rows::GatherEmbeddingRows;

#[derive(Debug)]
pub struct EmbeddingLookupKernels {
    kernels: LoadedCudaKernelFamily<EmbeddingLookupKernel>,
}

impl EmbeddingLookupKernels {
    /// # Errors
    ///
    /// Returns the [`EmbeddingLookupKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, EmbeddingLookupKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(EmbeddingLookupKernelsError::KernelsNotLoaded)
    }

    /// Validates and queues an embedding lookup launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`EmbeddingLookupKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &EmbeddingLookupLaunch,
    ) -> Result<(), EmbeddingLookupKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch_on_optional_stream(device, Some(stream), launch, planned))
    }

    /// # Errors
    ///
    /// Returns the [`EmbeddingLookupKernelsError`] of invalid arguments, or of a kernel that cannot be launched or does not complete.
    pub fn gather_embedding_rows(
        &self,
        device: &CudaDevice,
        gather_embedding_rows: GatherEmbeddingRows,
    ) -> Result<(), EmbeddingLookupKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &EmbeddingLookupLaunch::GatherEmbeddingRows(gather_embedding_rows),
        )
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`EmbeddingLookupKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &EmbeddingLookupLaunch,
        planned: PlannedKernelLaunch<EmbeddingLookupKernel>,
    ) -> Result<(), EmbeddingLookupKernelsError> {
        self.launch_on_optional_stream(device, None, launch, planned)
    }

    /// # Errors
    ///
    /// Returns the [`EmbeddingLookupKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), EmbeddingLookupKernelsError> {
        self.kernels
            .unload(device)
            .map_err(EmbeddingLookupKernelsError::KernelsNotUnloaded)
    }

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        launch: &EmbeddingLookupLaunch,
        planned: PlannedKernelLaunch<EmbeddingLookupKernel>,
    ) -> Result<(), EmbeddingLookupKernelsError> {
        let GatherEmbeddingRows {
            embedding_rows,
            embedding_row_count,
            column_count,
            token_ids,
            gathered_rows,
            ..
        } = launch.arguments();
        let mut embedding_rows_pointer = embedding_rows.device_pointer;
        let mut embedding_row_count = embedding_row_count.get();
        let mut column_count = column_count.get();
        let mut token_ids_pointer = token_ids.device_pointer;
        let mut gathered_rows_pointer = gathered_rows.device_pointer;

        self.kernels
            .launch_on_optional_stream(
                device,
                stream,
                planned,
                &mut [
                    (&raw mut embedding_rows_pointer).cast(),
                    (&raw mut embedding_row_count).cast(),
                    (&raw mut column_count).cast(),
                    (&raw mut token_ids_pointer).cast(),
                    (&raw mut gathered_rows_pointer).cast(),
                ],
            )
            .map_err(EmbeddingLookupKernelsError::KernelNotRun)
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &EmbeddingLookupLaunch,
    ) -> Result<(), EmbeddingLookupKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch(device, launch, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(EmbeddingLookupKernelsError::KernelNotRun)
            })
    }
}
