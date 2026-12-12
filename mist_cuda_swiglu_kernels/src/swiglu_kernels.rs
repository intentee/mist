use std::ffi::c_void;
use std::ptr;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

use crate::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use crate::swiglu_kernel::SwigluKernel;
use crate::swiglu_kernels_error::SwigluKernelsError;
use crate::swiglu_launch::SwigluLaunch;
use crate::swiglu_rows::SwigluRows;

#[derive(Debug)]
pub struct SwigluKernels {
    kernels: LoadedCudaKernelFamily<SwigluKernel>,
}

impl SwigluKernels {
    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, SwigluKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(SwigluKernelsError::KernelsNotLoaded)
    }

    /// Validates and queues a `SwiGLU` launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &SwigluLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), SwigluKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape);

        launch.validate(fixed_shape).and_then(|()| {
            self.launch_on_optional_stream(device, Some(stream), launch, planned, dependent_launch)
        })
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &SwigluLaunch,
        planned: PlannedKernelLaunch<SwigluKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), SwigluKernelsError> {
        self.launch_on_optional_stream(device, None, launch, planned, dependent_launch)
    }

    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of columns that are not whole NVFP4 blocks, of rows or codes that are not vector aligned, of a buffer too small for its operands or input global scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn swiglu_and_quantize_nvfp4_rows(
        &self,
        device: &CudaDevice,
        swiglu_and_quantize_nvfp4_rows: SwigluAndQuantizeNvfp4Rows,
    ) -> Result<(), SwigluKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &SwigluLaunch::SwigluAndQuantizeNvfp4Rows(swiglu_and_quantize_nvfp4_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of a buffer too small for its elements, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn swiglu_rows(
        &self,
        device: &CudaDevice,
        swiglu_rows: SwigluRows,
    ) -> Result<(), SwigluKernelsError> {
        self.validate_then_launch_and_await(device, &SwigluLaunch::SwigluRows(swiglu_rows))
    }

    /// # Errors
    ///
    /// Returns the [`SwigluKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), SwigluKernelsError> {
        self.kernels
            .unload(device)
            .map_err(SwigluKernelsError::KernelsNotUnloaded)
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        planned: PlannedKernelLaunch<SwigluKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), SwigluKernelsError> {
        self.kernels
            .launch_on_optional_stream(device, stream, planned, kernel_parameters)
            .map_err(SwigluKernelsError::KernelNotRun)
    }

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        launch: &SwigluLaunch,
        planned: PlannedKernelLaunch<SwigluKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), SwigluKernelsError> {
        match *launch {
            SwigluLaunch::SwigluAndQuantizeNvfp4Rows(arguments) => self
                .launch_swiglu_and_quantize_nvfp4_rows(
                    device,
                    stream,
                    arguments,
                    planned,
                    dependent_launch,
                ),
            SwigluLaunch::SwigluRows(arguments) => {
                self.launch_swiglu_rows(device, stream, arguments, planned, dependent_launch)
            }
        }
    }

    fn launch_swiglu_and_quantize_nvfp4_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        SwigluAndQuantizeNvfp4Rows {
            gate,
            up,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows,
                },
        }: SwigluAndQuantizeNvfp4Rows,
        planned: PlannedKernelLaunch<SwigluKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), SwigluKernelsError> {
        let column_count = row_bytes.columns();

        let mut gate_rows_pointer = gate.rows.device_pointer;
        let mut up_rows_pointer = up.rows.device_pointer;
        let mut input_global_scale_pointer = input_global_scale.device_pointer;
        let mut packed_code_rows_pointer = packed_code_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;
        let mut counts = [
            gate.row_column_count.get(),
            gate.first_column,
            up.row_column_count.get(),
            up.first_column,
            token_count.get(),
            column_count.get(),
        ];
        let [
            gate_token_row_column_count_argument,
            first_gate_column_argument,
            up_token_row_column_count_argument,
            first_up_column_argument,
            row_count_argument,
            column_count_argument,
        ] = &mut counts;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut gate_rows_pointer).cast(),
                ptr::from_mut(gate_token_row_column_count_argument).cast(),
                ptr::from_mut(first_gate_column_argument).cast(),
                (&raw mut up_rows_pointer).cast(),
                ptr::from_mut(up_token_row_column_count_argument).cast(),
                ptr::from_mut(first_up_column_argument).cast(),
                ptr::from_mut(row_count_argument).cast(),
                ptr::from_mut(column_count_argument).cast(),
                (&raw mut input_global_scale_pointer).cast(),
                (&raw mut packed_code_rows_pointer).cast(),
                (&raw mut block_scale_rows_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    fn launch_swiglu_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        SwigluRows {
            gate,
            up,
            column_count,
            output_rows,
            ..
        }: SwigluRows,
        planned: PlannedKernelLaunch<SwigluKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), SwigluKernelsError> {
        let mut gate_rows_pointer = gate.rows.device_pointer;
        let mut up_rows_pointer = up.rows.device_pointer;
        let mut output_rows_pointer = output_rows.device_pointer;
        let mut counts = [
            gate.row_column_count.get(),
            gate.first_column,
            up.row_column_count.get(),
            up.first_column,
            column_count.get(),
        ];
        let [
            gate_token_row_column_count_argument,
            first_gate_column_argument,
            up_token_row_column_count_argument,
            first_up_column_argument,
            column_count_argument,
        ] = &mut counts;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut gate_rows_pointer).cast(),
                ptr::from_mut(gate_token_row_column_count_argument).cast(),
                ptr::from_mut(first_gate_column_argument).cast(),
                (&raw mut up_rows_pointer).cast(),
                ptr::from_mut(up_token_row_column_count_argument).cast(),
                ptr::from_mut(first_up_column_argument).cast(),
                ptr::from_mut(column_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &SwigluLaunch,
    ) -> Result<(), SwigluKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch(device, launch, planned, DependentLaunch::AtCompletion))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(SwigluKernelsError::KernelNotRun)
            })
    }
}
