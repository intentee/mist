use std::ffi::c_void;

use mist_batch_dimension_expressions::count_expression::CountExpression;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

use crate::affine_rows::AffineRows;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::dense_projection_launch::DenseProjectionLaunch;
use crate::dense_projection_recorded_launch::DenseProjectionRecordedLaunch;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::linear_rows::LinearRows;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::paired_bf16_projection::PairedBf16Projection;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::tensor_map_layout::TensorMapLayout;
use crate::vocabulary_logit_projection::VocabularyLogitProjection;

#[derive(Debug)]
pub struct DenseProjectionKernels {
    kernels: LoadedCudaKernelFamily<DenseProjectionKernel>,
}

impl DenseProjectionKernels {
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of kernels that cannot be loaded.
    pub fn load(device: &CudaDevice) -> Result<Self, DenseProjectionKernelsError> {
        LoadedCudaKernelFamily::load(device)
            .map(|kernels| Self { kernels })
            .map_err(DenseProjectionKernelsError::KernelsNotLoaded)
    }
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its F32 rows, weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_affine_rows(
        &self,
        device: &CudaDevice,
        f32_affine_rows: AffineRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::F32AffineRows(f32_affine_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, F32 weight or F32 logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_weight_logit_rows(
        &self,
        device: &CudaDevice,
        f32_weight_logit_rows: LinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::F32WeightLogitRows(f32_weight_logit_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns past the grid limit, of a buffer too small for its code rows, token scales, weight code rows, output channel scales or output rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn fp8_e4m3_linear_rows(
        &self,
        device: &CudaDevice,
        fp8_e4m3_linear_rows: Fp8E4m3LinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::Fp8E4m3LinearRows(fp8_e4m3_linear_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of a buffer too small for its code rows, scales, weight or output segments, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn fp8_e4m3_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        fp8_e4m3_split_output_linear_rows: Fp8E4m3SplitOutputLinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(fp8_e4m3_split_output_linear_rows),
        )
    }

    /// Queues a validated launch on the device's default stream, encoding the tensor maps of a launch its kernel stages through TMA.
    ///
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of a tensor map that cannot be encoded or of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &DenseProjectionLaunch,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        match *launch {
            DenseProjectionLaunch::F32AffineRows(arguments) => {
                self.launch_f32_affine_rows(device, arguments, planned)
            }
            DenseProjectionLaunch::F32WeightLogitRows(arguments) => {
                self.launch_f32_weight_logit_rows(device, arguments, planned)
            }
            DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(arguments) => self
                .launch_paired_fp8_e4m3_and_bf16_projections_encoding_tensor_maps(
                    device, arguments, planned,
                ),
            DenseProjectionLaunch::Fp8E4m3LinearRows(arguments) => {
                self.launch_fp8_e4m3_linear_rows_encoding_tensor_maps(device, arguments, planned)
            }
            DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(arguments) => self
                .launch_fp8_e4m3_split_output_linear_rows_encoding_tensor_maps(
                    device, arguments, planned,
                ),
            DenseProjectionLaunch::LinearRows(arguments) => {
                self.launch_linear_rows_encoding_tensor_maps(device, arguments, planned)
            }
            DenseProjectionLaunch::RouterLogitRows(arguments) => {
                self.launch_projection(device, arguments, planned)
            }
            DenseProjectionLaunch::LowRankUpdatedLinearRows(arguments) => {
                self.launch_low_rank_updated_linear_rows(device, arguments, planned)
            }
            DenseProjectionLaunch::Nvfp4LinearRows(arguments) => {
                self.launch_nvfp4_linear_rows_encoding_tensor_maps(device, arguments, planned)
            }
            DenseProjectionLaunch::SplitOutputLinearRows(arguments) => self
                .launch_split_output_linear_rows_encoding_tensor_maps(device, arguments, planned),
        }
    }

    /// Queues a recorded launch for a round on the device's default stream, its row counts resolved by `round_counts`.
    ///
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of tensor maps a TMA-staged launch was recorded without or of a kernel that cannot be launched.
    pub fn launch_recorded<TCountExpression: CountExpression>(
        &self,
        device: &CudaDevice,
        recorded: &DenseProjectionRecordedLaunch<TCountExpression>,
        round_counts: &TCountExpression::RoundCounts,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        match recorded {
            DenseProjectionRecordedLaunch::Fp8E4m3LinearRows {
                arguments,
                tensor_maps,
            } => self.launch_fp8_e4m3_linear_rows(
                device,
                arguments.resolve(round_counts),
                tensor_maps,
                planned,
            ),
            DenseProjectionRecordedLaunch::Fp8E4m3SplitOutputLinearRows {
                arguments,
                tensor_maps,
            } => self.launch_fp8_e4m3_split_output_linear_rows(
                device,
                arguments.resolve(round_counts),
                tensor_maps,
                planned,
            ),
            DenseProjectionRecordedLaunch::LinearRows {
                arguments,
                tensor_maps,
            } => self.launch_linear_rows(
                device,
                arguments.resolve(round_counts),
                tensor_maps.as_deref(),
                planned,
            ),
            DenseProjectionRecordedLaunch::Nvfp4LinearRows {
                arguments,
                tensor_maps,
            } => self.launch_nvfp4_linear_rows(
                device,
                arguments.resolve(round_counts),
                tensor_maps.as_deref(),
                planned,
            ),
            DenseProjectionRecordedLaunch::PairedFp8E4m3AndBf16Projections {
                arguments,
                tensor_maps,
            } => self.launch_paired_fp8_e4m3_and_bf16_projections(
                device,
                arguments.resolve(round_counts),
                tensor_maps,
                planned,
            ),
            DenseProjectionRecordedLaunch::WithoutTensorMaps(launch) => {
                self.launch(device, &launch.resolve(round_counts), planned)
            }
            DenseProjectionRecordedLaunch::SplitOutputLinearRows {
                arguments,
                tensor_maps,
            } => self.launch_split_output_linear_rows(
                device,
                arguments.resolve(round_counts),
                tensor_maps.as_deref(),
                planned,
            ),
        }
    }

    /// Queues one launch of a vocabulary logit projection on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of a kernel that cannot be launched.
    pub fn launch_vocabulary_logit_projection(
        &self,
        device: &CudaDevice,
        &VocabularyLogitProjection { rows, .. }: &VocabularyLogitProjection,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.launch_projection(device, rows, planned)
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows or weight, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn linear_rows(
        &self,
        device: &CudaDevice,
        linear_rows: LinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(device, &DenseProjectionLaunch::LinearRows(linear_rows))
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns past the grid limit, of a buffer too small for its rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn low_rank_updated_linear_rows(
        &self,
        device: &CudaDevice,
        low_rank_updated_linear_rows: LowRankUpdatedLinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::LowRankUpdatedLinearRows(low_rank_updated_linear_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of input columns that are not whole NVFP4 blocks, of output columns past the grid limit, of a buffer too small for its rows, packed weight rows, block scales or global scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn nvfp4_linear_rows(
        &self,
        device: &CudaDevice,
        nvfp4_linear_rows: Nvfp4LinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::Nvfp4LinearRows(nvfp4_linear_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns past the grid limit, of unaligned operands, of a buffer too small for its code rows, scales, weights, output segments or BF16 output rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn paired_fp8_e4m3_and_bf16_projections(
        &self,
        device: &CudaDevice,
        paired_fp8_e4m3_and_bf16_projections: PairedFp8E4m3AndBf16Projections,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(
                paired_fp8_e4m3_and_bf16_projections,
            ),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, weight or F32 logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn router_logit_rows(
        &self,
        device: &CudaDevice,
        router_logit_rows: LinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::RouterLogitRows(router_logit_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of a buffer too small for its rows, weight or output segments, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn split_output_linear_rows(
        &self,
        device: &CudaDevice,
        split_output_linear_rows: SplitOutputLinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::SplitOutputLinearRows(split_output_linear_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), DenseProjectionKernelsError> {
        self.kernels
            .unload(device)
            .map_err(DenseProjectionKernelsError::KernelsNotUnloaded)
    }

    fn launch_f32_affine_rows(
        &self,
        device: &CudaDevice,
        AffineRows {
            projection:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            bias,
        }: AffineRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut bias_pointer = bias.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut bias_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_f32_weight_logit_rows(
        &self,
        device: &CudaDevice,
        f32_weight_logit_rows: LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.launch_projection(device, f32_weight_logit_rows, planned)
    }

    fn launch_fp8_e4m3_linear_rows(
        &self,
        device: &CudaDevice,
        Fp8E4m3LinearRows {
            input_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows: input_code_rows,
                    row_scales,
                },
            weight:
                Fp8E4m3Weight {
                    code_rows: weight_code_rows,
                    output_channel_scales,
                },
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        }: Fp8E4m3LinearRows,
        &tensor_maps: &RowGridOperandTensorMaps,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == DenseProjectionKernel::Fp8E4m3LinearMmaRowGridTilesStagedByTma {
            let mut tensor_maps_argument = tensor_maps;

            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut tensor_maps_argument).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        } else {
            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut weight_code_rows_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        }
    }

    fn launch_fp8_e4m3_linear_rows_encoding_tensor_maps(
        &self,
        device: &CudaDevice,
        arguments: Fp8E4m3LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_fp8_e4m3_linear_rows(device, arguments, &tensor_maps, planned)
            })
    }

    fn launch_fp8_e4m3_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        Fp8E4m3SplitOutputLinearRows {
            input_rows:
                Fp8E4m3ActivationRowsAndRowScales {
                    code_rows: input_code_rows,
                    row_scales,
                },
            weight:
                Fp8E4m3Weight {
                    code_rows: weight_code_rows,
                    output_channel_scales,
                },
            row_count,
            input_column_count,
            output_segments,
        }: Fp8E4m3SplitOutputLinearRows,
        &tensor_maps: &RowGridOperandTensorMaps,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel
            == DenseProjectionKernel::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma
        {
            let mut tensor_maps_argument = tensor_maps;

            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut tensor_maps_argument).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                ],
            )
        } else {
            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut weight_code_rows_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                ],
            )
        }
    }

    fn launch_fp8_e4m3_split_output_linear_rows_encoding_tensor_maps(
        &self,
        device: &CudaDevice,
        arguments: Fp8E4m3SplitOutputLinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_fp8_e4m3_split_output_linear_rows(
                    device,
                    arguments,
                    &tensor_maps,
                    planned,
                )
            })
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), DenseProjectionKernelsError> {
        self.kernels
            .launch(device, planned, kernel_parameters)
            .map_err(DenseProjectionKernelsError::KernelNotRun)
    }

    fn launch_linear_rows(
        &self,
        device: &CudaDevice,
        arguments: LinearRows,
        tensor_maps: Option<&RowGridOperandTensorMaps>,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        if planned.kernel == DenseProjectionKernel::LinearMmaLargeRowGridTilesStagedByTma {
            let LinearRows {
                input_column_count,
                output_column_count,
                row_count,
                output_rows,
                ..
            } = arguments;
            let mut input_column_count_argument = input_column_count.get();
            let mut output_column_count_argument = output_column_count.get();
            let mut row_count_argument = row_count.get();
            let mut output_rows_pointer = output_rows.device_pointer;

            tensor_maps
                .copied()
                .ok_or(DenseProjectionKernelsError::LinearRowsTensorMapsAbsent)
                .and_then(|mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        planned,
                        &mut [
                            (&raw mut tensor_maps_argument).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut output_rows_pointer).cast(),
                        ],
                    )
                })
        } else {
            self.launch_projection(device, arguments, planned)
        }
    }

    fn launch_linear_rows_encoding_tensor_maps(
        &self,
        device: &CudaDevice,
        arguments: LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        arguments
            .tensor_maps_if_wide_enough_for_large_calls(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_linear_rows(device, arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_low_rank_updated_linear_rows(
        &self,
        device: &CudaDevice,
        LowRankUpdatedLinearRows {
            linear_rows:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            low_rank_rows,
            up_weight,
            rank,
            scale,
        }: LowRankUpdatedLinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut low_rank_rows_pointer = low_rank_rows.device_pointer;
        let mut up_weight_pointer = up_weight.device_pointer;
        let mut scale_argument = scale;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut rank_argument = rank.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut low_rank_rows_pointer).cast(),
                (&raw mut up_weight_pointer).cast(),
                (&raw mut scale_argument).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut rank_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_nvfp4_linear_rows(
        &self,
        device: &CudaDevice,
        Nvfp4LinearRows {
            input_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows: input_block_scale_rows,
                },
            weight:
                Nvfp4Weight {
                    packed_rows,
                    block_scale_rows,
                },
            accumulator_scales,
            output_columns_per_accumulator_scale,
            row_count,
            input_row_bytes,
            output_column_count,
            output_rows,
        }: Nvfp4LinearRows,
        tensor_maps: Option<&Nvfp4LinearTensorMaps>,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let input_column_count = input_row_bytes.columns();

        let mut packed_input_rows_pointer = packed_code_rows.device_pointer;
        let mut input_block_scale_rows_pointer = input_block_scale_rows.device_pointer;
        let mut packed_rows_pointer = packed_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;
        let mut accumulator_scales_pointer = accumulator_scales.device_pointer;
        let mut output_columns_per_accumulator_scale_argument =
            output_columns_per_accumulator_scale.get();
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == DenseProjectionKernel::Nvfp4LinearMmaRowGridTilesStagedByTma {
            tensor_maps
                .copied()
                .ok_or(DenseProjectionKernelsError::Nvfp4LinearTensorMapsAbsent)
                .and_then(
                    |Nvfp4LinearTensorMaps {
                         input: mut input_maps,
                         weight: mut weight_maps,
                     }| {
                        self.launch_kernel(
                            device,
                            planned,
                            &mut [
                                (&raw mut input_maps).cast(),
                                (&raw mut weight_maps).cast(),
                                (&raw mut accumulator_scales_pointer).cast(),
                                (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                                (&raw mut input_column_count_argument).cast(),
                                (&raw mut output_column_count_argument).cast(),
                                (&raw mut row_count_argument).cast(),
                                (&raw mut output_rows_pointer).cast(),
                            ],
                        )
                    },
                )
        } else {
            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut packed_input_rows_pointer).cast(),
                    (&raw mut input_block_scale_rows_pointer).cast(),
                    (&raw mut packed_rows_pointer).cast(),
                    (&raw mut block_scale_rows_pointer).cast(),
                    (&raw mut accumulator_scales_pointer).cast(),
                    (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        }
    }

    fn launch_nvfp4_linear_rows_encoding_tensor_maps(
        &self,
        device: &CudaDevice,
        arguments: Nvfp4LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_nvfp4_linear_rows(device, arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_paired_fp8_e4m3_and_bf16_projections(
        &self,
        device: &CudaDevice,
        PairedFp8E4m3AndBf16Projections {
            fp8_e4m3:
                Fp8E4m3SplitOutputLinearRows {
                    input_rows:
                        Fp8E4m3ActivationRowsAndRowScales {
                            code_rows: input_code_rows,
                            row_scales,
                        },
                    weight:
                        Fp8E4m3Weight {
                            code_rows: weight_code_rows,
                            output_channel_scales,
                        },
                    row_count,
                    input_column_count,
                    output_segments,
                },
            bf16:
                PairedBf16Projection {
                    input_rows: bf16_input_rows,
                    weight: bf16_weight,
                    output_column_count: bf16_output_column_count,
                    output_rows: bf16_output_rows,
                },
        }: PairedFp8E4m3AndBf16Projections,
        &PairedProjectionTensorMaps { fp8_e4m3, bf16 }: &PairedProjectionTensorMaps,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();
        let mut bf16_input_rows_pointer = bf16_input_rows.device_pointer;
        let mut bf16_weight_pointer = bf16_weight.device_pointer;
        let mut bf16_output_column_count_argument = bf16_output_column_count.get();
        let mut bf16_output_rows_pointer = bf16_output_rows.device_pointer;

        if planned.kernel
            == DenseProjectionKernel::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma
        {
            let mut fp8_e4m3_tensor_maps_argument = fp8_e4m3;
            let mut bf16_tensor_maps_argument = bf16;

            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut fp8_e4m3_tensor_maps_argument).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                    (&raw mut bf16_output_column_count_argument).cast(),
                    (&raw mut bf16_tensor_maps_argument).cast(),
                    (&raw mut bf16_output_rows_pointer).cast(),
                ],
            )
        } else {
            self.launch_kernel(
                device,
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut row_scales_pointer).cast(),
                    (&raw mut weight_code_rows_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                    (&raw mut bf16_input_rows_pointer).cast(),
                    (&raw mut bf16_weight_pointer).cast(),
                    (&raw mut bf16_output_column_count_argument).cast(),
                    (&raw mut bf16_output_rows_pointer).cast(),
                ],
            )
        }
    }

    fn launch_paired_fp8_e4m3_and_bf16_projections_encoding_tensor_maps(
        &self,
        device: &CudaDevice,
        arguments: PairedFp8E4m3AndBf16Projections,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        arguments
            .tensor_maps(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_paired_fp8_e4m3_and_bf16_projections(
                    device,
                    arguments,
                    &tensor_maps,
                    planned,
                )
            })
    }

    fn launch_projection(
        &self,
        device: &CudaDevice,
        LinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        }: LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        SplitOutputLinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        }: SplitOutputLinearRows,
        tensor_maps: Option<&RowGridOperandTensorMaps>,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel == DenseProjectionKernel::SplitOutputLinearMmaLargeRowGridTilesStagedByTma
        {
            return tensor_maps
                .copied()
                .ok_or(DenseProjectionKernelsError::SplitOutputLinearRowsTensorMapsAbsent)
                .and_then(|mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        planned,
                        &mut [
                            (&raw mut tensor_maps_argument).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut output_segments_argument).cast(),
                        ],
                    )
                });
        }

        self.launch_kernel(
            device,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_segments_argument).cast(),
            ],
        )
    }

    fn launch_split_output_linear_rows_encoding_tensor_maps(
        &self,
        device: &CudaDevice,
        arguments: SplitOutputLinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        arguments
            .tensor_maps_if_wide_enough_for_large_calls(TensorMapLayout::encoded)
            .and_then(|tensor_maps| {
                self.launch_split_output_linear_rows(
                    device,
                    arguments,
                    tensor_maps.as_ref(),
                    planned,
                )
            })
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &DenseProjectionLaunch,
    ) -> Result<(), DenseProjectionKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch(device, launch, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(DenseProjectionKernelsError::KernelNotRun)
            })
    }
}
