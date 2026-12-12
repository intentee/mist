use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;

use crate::highest_vocabulary_logit_rows::HighestVocabularyLogitRows;
use crate::logit_argmax_kernel::LogitArgmaxKernel;
use crate::logit_argmax_kernels_error::LogitArgmaxKernelsError;

#[derive(Debug)]
pub struct LogitArgmaxKernels {
    kernels: LoadedCudaKernelFamily<LogitArgmaxKernel>,
    resident_thread_capacity: NonZeroU32,
}

impl LogitArgmaxKernels {
    /// # Errors
    ///
    /// Returns the [`LogitArgmaxKernelsError`] of kernels that cannot be loaded, or of a resident thread capacity the device does not report.
    pub fn load(device: &CudaDevice) -> Result<Self, LogitArgmaxKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map_err(LogitArgmaxKernelsError::KernelsNotLoaded)
            .and_then(|kernels| {
                device
                    .resident_thread_capacity()
                    .map_err(LogitArgmaxKernelsError::ResidentThreadCapacityNotQueried)
                    .map(|resident_thread_capacity| Self {
                        kernels,
                        resident_thread_capacity,
                    })
            })
    }

    /// Validates and queues an argmax launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`LogitArgmaxKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        highest_vocabulary_logit_rows: HighestVocabularyLogitRows,
    ) -> Result<(), LogitArgmaxKernelsError> {
        let planned = self.planned_launch(&highest_vocabulary_logit_rows);

        highest_vocabulary_logit_rows.validate().and_then(|()| {
            self.launch_on_optional_stream(
                device,
                Some(stream),
                highest_vocabulary_logit_rows,
                planned,
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`LogitArgmaxKernelsError`] of a buffer too small for its logits, token bits or highest logits, of a buffer whose required byte count overflows, or of a kernel that cannot be launched or does not complete.
    pub fn highest_vocabulary_logit_rows(
        &self,
        device: &CudaDevice,
        highest_vocabulary_logit_rows: HighestVocabularyLogitRows,
    ) -> Result<(), LogitArgmaxKernelsError> {
        let planned = self.planned_launch(&highest_vocabulary_logit_rows);

        highest_vocabulary_logit_rows
            .validate()
            .and_then(|()| self.launch(device, highest_vocabulary_logit_rows, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(LogitArgmaxKernelsError::KernelNotRun)
            })
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`LogitArgmaxKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        highest_vocabulary_logit_rows: HighestVocabularyLogitRows,
        planned: PlannedKernelLaunch<LogitArgmaxKernel>,
    ) -> Result<(), LogitArgmaxKernelsError> {
        self.launch_on_optional_stream(device, None, highest_vocabulary_logit_rows, planned)
    }

    #[must_use]
    pub const fn planned_launch(
        &self,
        highest_vocabulary_logit_rows: &HighestVocabularyLogitRows,
    ) -> PlannedKernelLaunch<LogitArgmaxKernel> {
        highest_vocabulary_logit_rows
            .fixed_launch_shape(self.resident_thread_capacity)
            .planned_launch(
                LogitArgmaxKernel::HighestVocabularyLogitRows,
                highest_vocabulary_logit_rows.row_count.get(),
            )
    }

    /// # Errors
    ///
    /// Returns the [`LogitArgmaxKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), LogitArgmaxKernelsError> {
        self.kernels
            .unload(device)
            .map_err(LogitArgmaxKernelsError::KernelsNotUnloaded)
    }

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        HighestVocabularyLogitRows {
            logit_rows,
            vocabulary_token_bits,
            logit_row_width,
            highest_logits,
            ..
        }: HighestVocabularyLogitRows,
        planned: PlannedKernelLaunch<LogitArgmaxKernel>,
    ) -> Result<(), LogitArgmaxKernelsError> {
        let mut logit_rows_pointer = logit_rows.device_pointer;
        let mut vocabulary_token_bits_pointer = vocabulary_token_bits.device_pointer;
        let mut token_count_argument = logit_row_width.get();
        let mut highest_logits_pointer = highest_logits.device_pointer;

        self.kernels
            .launch_on_optional_stream(
                device,
                stream,
                planned,
                &mut [
                    (&raw mut logit_rows_pointer).cast(),
                    (&raw mut vocabulary_token_bits_pointer).cast(),
                    (&raw mut token_count_argument).cast(),
                    (&raw mut highest_logits_pointer).cast(),
                ],
            )
            .map_err(LogitArgmaxKernelsError::KernelNotRun)
    }
}
