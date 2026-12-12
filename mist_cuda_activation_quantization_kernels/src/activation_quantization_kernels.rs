use std::ffi::c_void;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

use crate::activation_quantization_kernel::ActivationQuantizationKernel;
use crate::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use crate::activation_quantization_launch::ActivationQuantizationLaunch;
use crate::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use crate::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;

#[derive(Debug)]
pub struct ActivationQuantizationKernels {
    kernels: LoadedCudaKernelFamily<ActivationQuantizationKernel>,
}

impl ActivationQuantizationKernels {
    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, ActivationQuantizationKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(ActivationQuantizationKernelsError::KernelsNotLoaded)
    }

    /// Validates and queues an activation quantization launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &ActivationQuantizationLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch.validate().and_then(|()| {
            self.launch_on_optional_stream(device, Some(stream), launch, planned, dependent_launch)
        })
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &ActivationQuantizationLaunch,
        planned: PlannedKernelLaunch<ActivationQuantizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        self.launch_on_optional_stream(device, None, launch, planned, dependent_launch)
    }

    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of invalid arguments, or of a kernel that cannot be launched or does not complete.
    pub fn quantize_fp8_e4m3_token_rows(
        &self,
        device: &CudaDevice,
        quantize_fp8_e4m3_token_rows: QuantizeFp8E4m3TokenRows,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &ActivationQuantizationLaunch::QuantizeFp8E4m3TokenRows(quantize_fp8_e4m3_token_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of invalid arguments, or of a kernel that cannot be launched or does not complete.
    pub fn quantize_nvfp4_token_rows(
        &self,
        device: &CudaDevice,
        quantize_nvfp4_token_rows: QuantizeNvfp4TokenRows,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &ActivationQuantizationLaunch::QuantizeNvfp4TokenRows(quantize_nvfp4_token_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`ActivationQuantizationKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), ActivationQuantizationKernelsError> {
        self.kernels
            .unload(device)
            .map_err(ActivationQuantizationKernelsError::KernelsNotUnloaded)
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        planned: PlannedKernelLaunch<ActivationQuantizationKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), ActivationQuantizationKernelsError> {
        self.kernels
            .launch_on_optional_stream(device, stream, planned, kernel_parameters)
            .map_err(ActivationQuantizationKernelsError::KernelNotRun)
    }

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        launch: &ActivationQuantizationLaunch,
        planned: PlannedKernelLaunch<ActivationQuantizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        match *launch {
            ActivationQuantizationLaunch::QuantizeFp8E4m3TokenRows(arguments) => self
                .launch_quantize_fp8_e4m3_token_rows(
                    device,
                    stream,
                    arguments,
                    planned,
                    dependent_launch,
                ),
            ActivationQuantizationLaunch::QuantizeNvfp4TokenRows(arguments) => {
                self.launch_quantize_nvfp4_token_rows(device, stream, arguments, planned)
            }
        }
    }

    fn launch_quantize_fp8_e4m3_token_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        QuantizeFp8E4m3TokenRows {
            input_rows,
            column_count,
            quantized_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows,
                    row_scales,
                },
            ..
        }: QuantizeFp8E4m3TokenRows,
        planned: PlannedKernelLaunch<ActivationQuantizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut code_rows_pointer = code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut dependent_launch_argument = dependent_launch.kernel_parameter();

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut code_rows_pointer).cast(),
                (&raw mut row_scales_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    fn launch_quantize_nvfp4_token_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        QuantizeNvfp4TokenRows {
            input_rows,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows,
                },
        }: QuantizeNvfp4TokenRows,
        planned: PlannedKernelLaunch<ActivationQuantizationKernel>,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut row_count_argument = token_count.get();
        let mut column_count_argument = row_bytes.columns().get();
        let mut input_global_scale_pointer = input_global_scale.device_pointer;
        let mut packed_code_rows_pointer = packed_code_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut input_global_scale_pointer).cast(),
                (&raw mut packed_code_rows_pointer).cast(),
                (&raw mut block_scale_rows_pointer).cast(),
            ],
        )
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &ActivationQuantizationLaunch,
    ) -> Result<(), ActivationQuantizationKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch(device, launch, planned, DependentLaunch::AtCompletion))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(ActivationQuantizationKernelsError::KernelNotRun)
            })
    }
}
