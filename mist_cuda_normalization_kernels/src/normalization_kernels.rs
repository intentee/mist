use std::ffi::c_void;
use std::ptr;

use mist_batch_dimension_expressions::dependent_launch::DependentLaunch;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

use crate::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::layer_norm_rows::LayerNormRows;
use crate::normalization_kernel::NormalizationKernel;
use crate::normalization_kernels_error::NormalizationKernelsError;
use crate::normalization_launch::NormalizationLaunch;
use crate::normalized_rows_quantization::NormalizedRowsQuantization;
use crate::rms_norm_rows::RmsNormRows;

#[derive(Debug)]
pub struct NormalizationKernels {
    kernels: LoadedCudaKernelFamily<NormalizationKernel>,
}

impl NormalizationKernels {
    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, NormalizationKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(NormalizationKernelsError::KernelsNotLoaded)
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a buffer too small for its rows, scale or quantized rows, of NVFP4 rows that are not whole blocks, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn add_rms_norm_and_quantize_rows(
        &self,
        device: &CudaDevice,
        add_rms_norm_and_quantize_rows: AddRmsNormAndQuantizeRows,
    ) -> Result<(), NormalizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &NormalizationLaunch::AddRmsNormAndQuantize(add_rms_norm_and_quantize_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a buffer too small for its rows or scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn add_rms_norm_rows(
        &self,
        device: &CudaDevice,
        add_rms_norm_rows: AddRmsNormRows,
    ) -> Result<(), NormalizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &NormalizationLaunch::AddRmsNorm(add_rms_norm_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a buffer too small for its F32 rows, F32 weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_layer_norm_rows(
        &self,
        device: &CudaDevice,
        f32_layer_norm_rows: LayerNormRows,
    ) -> Result<(), NormalizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &NormalizationLaunch::F32LayerNorm(f32_layer_norm_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a buffer too small for its rows, gates or scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn gated_rms_norm_rows(
        &self,
        device: &CudaDevice,
        gated_rms_norm_rows: GatedRmsNormRows,
    ) -> Result<(), NormalizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &NormalizationLaunch::GatedRmsNorm(gated_rms_norm_rows),
        )
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &NormalizationLaunch,
        planned: PlannedKernelLaunch<NormalizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), NormalizationKernelsError> {
        match *launch {
            NormalizationLaunch::AddRmsNormAndQuantize(arguments) => self
                .launch_add_rms_norm_and_quantize_rows(
                    device,
                    arguments,
                    planned,
                    dependent_launch,
                ),
            NormalizationLaunch::AddRmsNorm(arguments) => {
                self.launch_add_rms_norm_rows(device, arguments, planned, dependent_launch)
            }
            NormalizationLaunch::F32LayerNorm(arguments)
            | NormalizationLaunch::LayerNorm(arguments) => {
                self.launch_layer_norm(device, arguments, planned)
            }
            NormalizationLaunch::GatedRmsNorm(arguments) => {
                self.launch_gated_rms_norm_rows(device, arguments, planned, dependent_launch)
            }
            NormalizationLaunch::RmsNorm(arguments) => {
                self.launch_rms_norm_rows(device, arguments, planned, dependent_launch)
            }
        }
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a buffer too small for its rows, F32 weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn layer_norm_rows(
        &self,
        device: &CudaDevice,
        layer_norm_rows: LayerNormRows,
    ) -> Result<(), NormalizationKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &NormalizationLaunch::LayerNorm(layer_norm_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a buffer too small for its rows or weight, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn rms_norm_rows(
        &self,
        device: &CudaDevice,
        rms_norm_rows: RmsNormRows,
    ) -> Result<(), NormalizationKernelsError> {
        self.validate_then_launch_and_await(device, &NormalizationLaunch::RmsNorm(rms_norm_rows))
    }

    /// # Errors
    ///
    /// Returns the [`NormalizationKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), NormalizationKernelsError> {
        self.kernels
            .unload(device)
            .map_err(NormalizationKernelsError::KernelsNotUnloaded)
    }

    fn launch_add_rms_norm_and_quantize_rows(
        &self,
        device: &CudaDevice,
        AddRmsNormAndQuantizeRows {
            norm:
                AddRmsNormRows {
                    residual_rows,
                    branch_rows,
                    sum_rows,
                    scale,
                    epsilon,
                    column_count,
                    normalized_rows,
                    ..
                },
            quantization,
        }: AddRmsNormAndQuantizeRows,
        planned: PlannedKernelLaunch<NormalizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), NormalizationKernelsError> {
        let mut residual_rows_pointer = residual_rows.device_pointer;
        let mut branch_rows_pointer = branch_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut sum_rows_pointer = sum_rows.device_pointer;
        let mut normalized_rows_pointer = normalized_rows.device_pointer;
        let mut quantized_pointers = match quantization {
            NormalizedRowsQuantization::Fp8E4m3(Fp8E4m3ActivationRowsAndRowScales {
                code_rows,
                row_scales,
            }) => vec![code_rows.device_pointer, row_scales.device_pointer],
            NormalizedRowsQuantization::Nvfp4 {
                input_global_scale,
                quantized_rows:
                    Nvfp4ActivationRowsAndBlockScales {
                        packed_code_rows,
                        block_scale_rows,
                    },
                ..
            } => vec![
                input_global_scale.device_pointer,
                packed_code_rows.device_pointer,
                block_scale_rows.device_pointer,
            ],
        };
        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        let mut kernel_parameters: Vec<*mut c_void> = vec![
            (&raw mut residual_rows_pointer).cast(),
            (&raw mut branch_rows_pointer).cast(),
            (&raw mut scale_pointer).cast(),
            (&raw mut epsilon).cast(),
            (&raw mut column_count).cast(),
            (&raw mut sum_rows_pointer).cast(),
            (&raw mut normalized_rows_pointer).cast(),
        ];

        kernel_parameters.extend(
            quantized_pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast::<c_void>()),
        );

        kernel_parameters.push((&raw mut dependent_launch_argument).cast());

        self.launch_kernel(device, planned, &mut kernel_parameters)
    }

    fn launch_add_rms_norm_rows(
        &self,
        device: &CudaDevice,
        AddRmsNormRows {
            residual_rows,
            branch_rows,
            sum_rows,
            scale,
            epsilon,
            column_count,
            normalized_rows,
            ..
        }: AddRmsNormRows,
        planned: PlannedKernelLaunch<NormalizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), NormalizationKernelsError> {
        let mut residual_rows_pointer = residual_rows.device_pointer;
        let mut branch_rows_pointer = branch_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut sum_rows_pointer = sum_rows.device_pointer;
        let mut normalized_rows_pointer = normalized_rows.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut residual_rows_pointer).cast(),
                (&raw mut branch_rows_pointer).cast(),
                (&raw mut scale_pointer).cast(),
                (&raw mut epsilon).cast(),
                (&raw mut column_count).cast(),
                (&raw mut sum_rows_pointer).cast(),
                (&raw mut normalized_rows_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    fn launch_gated_rms_norm_rows(
        &self,
        device: &CudaDevice,
        GatedRmsNormRows {
            input_rows,
            gate_rows,
            scale,
            epsilon,
            token_count,
            heads_per_token,
            column_count,
            output_rows,
            ..
        }: GatedRmsNormRows,
        planned: PlannedKernelLaunch<NormalizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), NormalizationKernelsError> {
        let column_count = column_count.get();
        let mut row_count_argument = token_count.get().saturating_mul(heads_per_token.get());
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut gate_rows_pointer = gate_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon_argument = epsilon;
        let mut column_count_argument = column_count;
        let mut output_rows_pointer = output_rows.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut gate_rows_pointer).cast(),
                (&raw mut scale_pointer).cast(),
                (&raw mut epsilon_argument).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<NormalizationKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), NormalizationKernelsError> {
        self.kernels
            .launch(device, planned, kernel_parameters)
            .map_err(NormalizationKernelsError::KernelNotRun)
    }

    fn launch_layer_norm(
        &self,
        device: &CudaDevice,
        LayerNormRows {
            input_rows,
            weight,
            bias,
            epsilon,
            column_count,
            output_rows,
            ..
        }: LayerNormRows,
        planned: PlannedKernelLaunch<NormalizationKernel>,
    ) -> Result<(), NormalizationKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut bias_pointer = bias.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut bias_pointer).cast(),
                (&raw mut epsilon).cast(),
                (&raw mut column_count).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_rms_norm_rows(
        &self,
        device: &CudaDevice,
        RmsNormRows {
            input_rows,
            scale,
            epsilon,
            column_count,
            output_rows,
            ..
        }: RmsNormRows,
        planned: PlannedKernelLaunch<NormalizationKernel>,
        dependent_launch: DependentLaunch,
    ) -> Result<(), NormalizationKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut scale_pointer).cast(),
                (&raw mut epsilon).cast(),
                (&raw mut column_count).cast(),
                (&raw mut output_rows_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &NormalizationLaunch,
    ) -> Result<(), NormalizationKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch(device, launch, planned, DependentLaunch::AtCompletion))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(NormalizationKernelsError::KernelNotRun)
            })
    }
}
