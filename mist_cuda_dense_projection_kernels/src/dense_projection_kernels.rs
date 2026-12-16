use std::ffi::c_void;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_quantized_activation_row_formats::fp8_e4m3_activation_rows_and_row_scales::Fp8E4m3ActivationRowsAndRowScales;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

use crate::constants::LINEAR_SCALE_SILU_SPLIT_K_FACTOR;
use crate::dense_projection_kernel::DenseProjectionKernel;
use crate::dense_projection_kernels_error::DenseProjectionKernelsError;
use crate::dense_projection_launch::DenseProjectionLaunch;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::linear_rows::LinearRows;
use crate::linear_scale_silu_rows::LinearScaleSiluRows;
use crate::linear_stream_mix_rows::LinearStreamMixRows;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::paired_bf16_projection::PairedBf16Projection;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::router_and_split_output_linear_rows::RouterAndSplitOutputLinearRows;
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

    /// Validates and queues a dense-projection launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of invalid arguments, of a tensor map that cannot be encoded, or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &DenseProjectionLaunch,
    ) -> Result<(), DenseProjectionKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch_on_optional_stream(device, Some(stream), launch, planned))
    }

    /// Validates and queues a vocabulary logit projection on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_vocabulary_logit_projection_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        projection: &VocabularyLogitProjection,
    ) -> Result<(), DenseProjectionKernelsError> {
        let fixed_shape = projection.fixed_launch_shape();
        let planned = projection.planned_launch(fixed_shape);

        projection.validate(fixed_shape).and_then(|()| {
            self.launch_vocabulary_logit_projection(device, Some(stream), projection, planned)
        })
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
        self.launch_on_optional_stream(device, None, launch, planned)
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
    /// Returns the [`DenseProjectionKernelsError`] of invalid arguments or a kernel launch failure.
    pub fn linear_scale_silu_rows(
        &self,
        device: &CudaDevice,
        linear_scale_silu_rows: LinearScaleSiluRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::LinearScaleSiluRows(linear_scale_silu_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`DenseProjectionKernelsError`] of invalid arguments or a kernel launch failure.
    pub fn linear_stream_mix_rows(
        &self,
        device: &CudaDevice,
        linear_stream_mix_rows: LinearStreamMixRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::LinearStreamMixRows(linear_stream_mix_rows),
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
    /// Returns the [`DenseProjectionKernelsError`] of invalid arguments or a kernel launch failure.
    pub fn router_and_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        router_and_split_output_linear_rows: RouterAndSplitOutputLinearRows,
    ) -> Result<(), DenseProjectionKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &DenseProjectionLaunch::RouterAndSplitOutputLinearRows(
                router_and_split_output_linear_rows,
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

    fn launch_fp8_e4m3_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: Fp8E4m3LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let Fp8E4m3LinearRows {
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
        } = arguments;
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut row_scales_pointer = row_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == DenseProjectionKernel::Fp8E4m3LinearMmaRowGridTilesStagedByTma {
            arguments
                .tensor_maps(TensorMapLayout::encoded)
                .and_then(|mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        stream,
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
                })
        } else {
            self.launch_kernel(
                device,
                stream,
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

    fn launch_fp8_e4m3_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: Fp8E4m3SplitOutputLinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let Fp8E4m3SplitOutputLinearRows {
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
        } = arguments;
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
            arguments
                .tensor_maps(TensorMapLayout::encoded)
                .and_then(|mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        stream,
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
                })
        } else {
            self.launch_kernel(
                device,
                stream,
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

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), DenseProjectionKernelsError> {
        self.kernels
            .launch_on_optional_stream(device, stream, planned, kernel_parameters)
            .map_err(DenseProjectionKernelsError::KernelNotRun)
    }

    fn launch_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: LinearRows,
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

            arguments
                .tensor_maps(TensorMapLayout::encoded)
                .and_then(|mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        stream,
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
            self.launch_projection(device, stream, arguments, planned)
        }
    }

    fn launch_linear_scale_silu_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: LinearScaleSiluRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let LinearScaleSiluRows {
            rows:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            mut pre_silu_scale,
            split_k_partials,
        } = arguments;
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if matches!(
            planned.kernel,
            DenseProjectionKernel::LinearMmaSplitKPartialTiles
                | DenseProjectionKernel::LinearMmaSplitKRowGridPartialTiles
        ) && let Some(partials) = split_k_partials
        {
            let mut partials_pointer = partials.device_pointer;
            let mut split_k_argument = LINEAR_SCALE_SILU_SPLIT_K_FACTOR;
            return self
                .launch_kernel(
                    device,
                    stream,
                    planned,
                    &mut [
                        (&raw mut input_rows_pointer).cast(),
                        (&raw mut weight_pointer).cast(),
                        (&raw mut input_column_count_argument).cast(),
                        (&raw mut output_column_count_argument).cast(),
                        (&raw mut row_count_argument).cast(),
                        (&raw mut split_k_argument).cast(),
                        (&raw mut partials_pointer).cast(),
                    ],
                )
                .and_then(|()| {
                    self.launch_kernel(
                        device,
                        stream,
                        arguments.reduce_planned_launch(),
                        &mut [
                            (&raw mut partials_pointer).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut split_k_argument).cast(),
                            (&raw mut pre_silu_scale).cast(),
                            (&raw mut output_rows_pointer).cast(),
                        ],
                    )
                });
        }

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut pre_silu_scale).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_linear_stream_mix_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        LinearStreamMixRows {
            input_rows,
            weight,
            normed_streams,
            stream_count,
            hidden_size,
            low_rank,
            row_count,
            output_rows,
        }: LinearStreamMixRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut normed_streams_pointer = normed_streams.device_pointer;
        let mut stream_count_argument = stream_count.get();
        let mut hidden_size_argument = hidden_size.get();
        let mut low_rank_argument = low_rank.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut normed_streams_pointer).cast(),
                (&raw mut stream_count_argument).cast(),
                (&raw mut hidden_size_argument).cast(),
                (&raw mut low_rank_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_nvfp4_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: Nvfp4LinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let Nvfp4LinearRows {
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
        } = arguments;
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

        if matches!(
            planned.kernel,
            DenseProjectionKernel::Nvfp4LinearMmaRowGridTilesStagedByTma
                | DenseProjectionKernel::Nvfp4LogitMmaRowGridTilesStagedByTma
        ) {
            arguments.tensor_maps(TensorMapLayout::encoded).and_then(
                |Nvfp4LinearTensorMaps {
                     input: mut input_maps,
                     weight: mut weight_maps,
                 }| {
                    self.launch_kernel(
                        device,
                        stream,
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
                stream,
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

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        launch: &DenseProjectionLaunch,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        match *launch {
            DenseProjectionLaunch::PairedFp8E4m3AndBf16Projections(arguments) => {
                self.launch_paired_fp8_e4m3_and_bf16_projections(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::Fp8E4m3LinearRows(arguments) => {
                self.launch_fp8_e4m3_linear_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::Fp8E4m3SplitOutputLinearRows(arguments) => {
                self.launch_fp8_e4m3_split_output_linear_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::LinearRows(arguments) => {
                self.launch_linear_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::LinearScaleSiluRows(arguments) => {
                self.launch_linear_scale_silu_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::LinearStreamMixRows(arguments) => {
                self.launch_linear_stream_mix_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::RouterAndSplitOutputLinearRows(arguments) => {
                self.launch_router_and_split_output_linear_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::RouterLogitRows(arguments) => {
                let full_projection = VocabularyLogitProjection::full_rows(arguments);
                self.launch_vocabulary_logit_projection(device, stream, &full_projection, planned)
            }
            DenseProjectionLaunch::Nvfp4LinearRows(arguments)
            | DenseProjectionLaunch::Nvfp4LogitRows(arguments) => {
                self.launch_nvfp4_linear_rows(device, stream, arguments, planned)
            }
            DenseProjectionLaunch::SplitOutputLinearRows(arguments) => {
                self.launch_split_output_linear_rows(device, stream, arguments, planned)
            }
        }
    }

    fn launch_paired_fp8_e4m3_and_bf16_projections(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: PairedFp8E4m3AndBf16Projections,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let PairedFp8E4m3AndBf16Projections {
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
        } = arguments;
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
            arguments.tensor_maps(TensorMapLayout::encoded).and_then(
                |PairedProjectionTensorMaps {
                     fp8_e4m3: mut fp8_e4m3_tensor_maps_argument,
                     bf16: mut bf16_tensor_maps_argument,
                 }| {
                    self.launch_kernel(
                        device,
                        stream,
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
                },
            )
        } else {
            self.launch_kernel(
                device,
                stream,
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

    fn launch_projection(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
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
            stream,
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

    fn launch_router_and_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: RouterAndSplitOutputLinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let mut input_rows_pointer = arguments.input_rows.device_pointer;
        let mut weight_pointer = arguments.weight.device_pointer;
        let mut input_column_count_argument = arguments.input_column_count.get();
        let mut output_column_count_argument = arguments.total_output_column_count().get();
        let mut row_count_argument = arguments.row_count.get();
        let mut destination_argument = arguments.destination_parameter();

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut destination_argument).cast(),
            ],
        )
    }

    fn launch_split_output_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: SplitOutputLinearRows,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let SplitOutputLinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        } = arguments;
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel == DenseProjectionKernel::SplitOutputLinearMmaLargeRowGridTilesStagedByTma
        {
            return arguments.tensor_maps(TensorMapLayout::encoded).and_then(
                |mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        stream,
                        planned,
                        &mut [
                            (&raw mut tensor_maps_argument).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut output_segments_argument).cast(),
                        ],
                    )
                },
            );
        }

        self.launch_kernel(
            device,
            stream,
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

    fn launch_vocabulary_logit_projection(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        projection: &VocabularyLogitProjection,
        planned: PlannedKernelLaunch<DenseProjectionKernel>,
    ) -> Result<(), DenseProjectionKernelsError> {
        let &VocabularyLogitProjection {
            rows:
                LinearRows {
                    input_rows,
                    weight,
                    row_count,
                    input_column_count,
                    output_column_count,
                    output_rows,
                },
            mut output_column_offset,
            output_row_stride,
        } = projection;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_row_stride_argument = output_row_stride.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == DenseProjectionKernel::LogitMmaLargeRowGridTilesStagedByTma {
            return projection
                .rows
                .tensor_maps(TensorMapLayout::encoded)
                .and_then(|mut tensor_maps_argument| {
                    self.launch_kernel(
                        device,
                        stream,
                        planned,
                        &mut [
                            (&raw mut tensor_maps_argument).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut row_count_argument).cast(),
                            (&raw mut output_column_offset).cast(),
                            (&raw mut output_row_stride_argument).cast(),
                            (&raw mut output_rows_pointer).cast(),
                        ],
                    )
                });
        }

        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut weight_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut output_column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut output_column_offset).cast(),
                (&raw mut output_row_stride_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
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
