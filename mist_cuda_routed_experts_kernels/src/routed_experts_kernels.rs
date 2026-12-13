use std::ffi::c_void;
use std::num::NonZeroU32;
use std::ptr;

use mist_cuda_cubin_kernel_launcher::fixed_launch_shape::FixedLaunchShape;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family::LoadedCudaKernelFamily;
use mist_cuda_cubin_kernel_launcher::planned_kernel_launch::PlannedKernelLaunch;
use mist_cuda_cubin_kernel_launcher::row_tiling::RowTiling;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_buffer_argument_checks::token_row_columns::TokenRowColumns;
use mist_cuda_quantized_activation_row_formats::nvfp4_activation_rows_and_block_scales::Nvfp4ActivationRowsAndBlockScales;

use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::constants::MULTI_BLOCK_EXPERT_GROUPING_THREADS;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::nvfp4_expert_gate_up_swiglu_quantize_rows::Nvfp4ExpertGateUpSwigluQuantizeRows;
use crate::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;
use crate::route_tokens::RouteTokens;
use crate::routed_experts_kernel::RoutedExpertsKernel;
use crate::routed_experts_kernels_error::RoutedExpertsKernelsError;
use crate::routed_experts_launch::RoutedExpertsLaunch;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;

#[derive(Debug)]
pub struct RoutedExpertsKernels {
    kernels: LoadedCudaKernelFamily<RoutedExpertsKernel>,
    multiprocessor_count: NonZeroU32,
}

impl RoutedExpertsKernels {
    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of kernels that cannot be loaded or a device whose multiprocessor count cannot be queried.
    pub fn load(device: &CudaDevice) -> Result<Self, RoutedExpertsKernelsError> {
        device
            .multiprocessor_count()
            .map_err(RoutedExpertsKernelsError::MultiprocessorCountNotQueried)
            .and_then(|multiprocessor_count| {
                LoadedCudaKernelFamily::load(device)
                    .map(|kernels| Self {
                        kernels,
                        multiprocessor_count,
                    })
                    .map_err(RoutedExpertsKernelsError::KernelsNotLoaded)
            })
    }
    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of a buffer too small for its weights, rows or gates, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn combine_expert_outputs(
        &self,
        device: &CudaDevice,
        combine_expert_outputs: CombineExpertOutputs,
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &RoutedExpertsLaunch::CombineExpertOutputs(combine_expert_outputs),
        )
    }

    /// Validates and queues a routed-experts launch on `stream`.
    ///
    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of invalid arguments or of a kernel that cannot be launched.
    pub fn enqueue_on_stream(
        &self,
        device: &CudaDevice,
        stream: &CudaStream,
        launch: &RoutedExpertsLaunch,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape, self.multiprocessor_count);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch_on_optional_stream(device, Some(stream), launch, planned))
    }

    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of routing past the kernels' limits, of a buffer too small for its assignments or expert tiles, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn group_expert_assignments(
        &self,
        device: &CudaDevice,
        group_expert_assignments: GroupExpertAssignments,
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &RoutedExpertsLaunch::GroupExpertAssignments(group_expert_assignments),
        )
    }

    /// Queues a validated launch on the device's default stream.
    ///
    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of a kernel that cannot be launched.
    pub fn launch(
        &self,
        device: &CudaDevice,
        launch: &RoutedExpertsLaunch,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.launch_on_optional_stream(device, None, launch, planned)
    }

    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of routing past the kernels' limits, of input columns that are not whole k groups, of accumulator scales shared by partial tiles, of output columns past the grid limit, of operands that are not 16-byte aligned, of a buffer too small for its rows, expert weights or tiles, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn nvfp4_expert_linear_rows(
        &self,
        device: &CudaDevice,
        nvfp4_expert_linear_rows: Nvfp4ExpertLinearRows,
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &RoutedExpertsLaunch::Nvfp4ExpertLinearRows(nvfp4_expert_linear_rows),
        )
    }

    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of routing past the kernels' limits, of a buffer too small for its logits, experts or weights, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn route_tokens(
        &self,
        device: &CudaDevice,
        route_tokens: RouteTokens,
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.validate_then_launch_and_await(device, &RoutedExpertsLaunch::RouteTokens(route_tokens))
    }

    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of routing past the kernels' limits, of columns that are not whole NVFP4 blocks, of gate, up or code rows that are not vector aligned, of a buffer too small for its operands, expert input global scales or tiles, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn swiglu_and_quantize_nvfp4_grouped_rows(
        &self,
        device: &CudaDevice,
        swiglu_and_quantize_nvfp4_grouped_rows: SwigluAndQuantizeNvfp4GroupedRows,
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.validate_then_launch_and_await(
            device,
            &RoutedExpertsLaunch::SwigluAndQuantizeNvfp4GroupedRows(
                swiglu_and_quantize_nvfp4_grouped_rows,
            ),
        )
    }

    /// # Errors
    ///
    /// Returns the [`RoutedExpertsKernelsError`] of a module the driver does not unload.
    pub fn unload(self, device: &CudaDevice) -> Result<(), RoutedExpertsKernelsError> {
        self.kernels
            .unload(device)
            .map_err(RoutedExpertsKernelsError::KernelsNotUnloaded)
    }

    fn launch_combine_expert_outputs(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        CombineExpertOutputs {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            experts_per_token,
            column_count,
            token_count,
            output_rows,
        }: CombineExpertOutputs,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let mut token_expert_routing_weights_pointer = token_expert_routing_weights.device_pointer;
        let mut assignment_grouped_row_indices_pointer =
            assignment_grouped_row_indices.device_pointer;
        let mut expert_output_rows_pointer = expert_output_rows.device_pointer;
        let mut experts_per_token_argument = experts_per_token.get();
        let mut column_count_argument = column_count.get();
        let mut token_count_argument = token_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut token_expert_routing_weights_pointer).cast(),
                (&raw mut assignment_grouped_row_indices_pointer).cast(),
                (&raw mut expert_output_rows_pointer).cast(),
                (&raw mut experts_per_token_argument).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut output_rows_pointer).cast(),
            ],
        )
    }

    fn launch_group_expert_assignments(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: GroupExpertAssignments,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let block_count = arguments.block_count();
        if block_count > 1 {
            return self.launch_group_expert_assignments_multi_block(
                device,
                stream,
                arguments,
                block_count,
            );
        }

        let GroupExpertAssignments {
            token_experts,
            routing:
                ExpertRouting {
                    expert_count,
                    experts_per_token,
                },
            token_count,
            grouped_row_token_indices,
            assignment_grouped_row_indices,
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
            ..
        } = arguments;
        let mut token_experts_pointer = token_experts.device_pointer;
        let mut token_count_argument = token_count.get();
        let mut experts_per_token_argument = experts_per_token.get();
        let mut expert_count_argument = expert_count.get();
        let mut grouped_row_token_indices_pointer = grouped_row_token_indices.device_pointer;
        let mut assignment_grouped_row_indices_pointer =
            assignment_grouped_row_indices.device_pointer;
        let mut tile_experts_pointer = tile_experts.device_pointer;
        let mut tile_first_rows_pointer = tile_first_rows.device_pointer;
        let mut tile_row_counts_pointer = tile_row_counts.device_pointer;
        let mut tile_count_pointer = tile_count.device_pointer;

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut token_experts_pointer).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut experts_per_token_argument).cast(),
                (&raw mut expert_count_argument).cast(),
                (&raw mut grouped_row_token_indices_pointer).cast(),
                (&raw mut assignment_grouped_row_indices_pointer).cast(),
                (&raw mut tile_experts_pointer).cast(),
                (&raw mut tile_first_rows_pointer).cast(),
                (&raw mut tile_row_counts_pointer).cast(),
                (&raw mut tile_count_pointer).cast(),
            ],
        )
    }

    fn launch_group_expert_assignments_multi_block(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        GroupExpertAssignments {
            token_experts,
            routing:
                ExpertRouting {
                    expert_count,
                    experts_per_token,
                },
            token_count,
            grouped_row_token_indices,
            assignment_grouped_row_indices,
            block_histograms,
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
        }: GroupExpertAssignments,
        mut block_count_argument: u32,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let mut token_experts_pointer = token_experts.device_pointer;
        let mut token_count_argument = token_count.get();
        let mut experts_per_token_argument = experts_per_token.get();
        let mut expert_count_argument = expert_count.get();
        let mut grouped_row_token_indices_pointer = grouped_row_token_indices.device_pointer;
        let mut assignment_grouped_row_indices_pointer =
            assignment_grouped_row_indices.device_pointer;
        let mut block_histograms_pointer = block_histograms.device_pointer;
        let mut tile_experts_pointer = tile_experts.device_pointer;
        let mut tile_first_rows_pointer = tile_first_rows.device_pointer;
        let mut tile_row_counts_pointer = tile_row_counts.device_pointer;
        let mut tile_count_pointer = tile_count.device_pointer;

        let multi_block_shape = FixedLaunchShape {
            block_count_y: 1,
            threads_per_block: MULTI_BLOCK_EXPERT_GROUPING_THREADS,
            row_tiling: RowTiling::Unavailable,
        };
        let count_launch = multi_block_shape.planned_launch(
            RoutedExpertsKernel::GroupExpertAssignmentsCountBlocks,
            block_count_argument,
        );
        let scan_launch = FixedLaunchShape::elementwise()
            .planned_launch(RoutedExpertsKernel::GroupExpertAssignmentsScanBlocks, 1);
        let scatter_launch = multi_block_shape.planned_launch(
            RoutedExpertsKernel::GroupExpertAssignmentsScatterBlocks,
            block_count_argument,
        );

        self.launch_kernel(
            device,
            stream,
            count_launch,
            &mut [
                (&raw mut token_experts_pointer).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut experts_per_token_argument).cast(),
                (&raw mut expert_count_argument).cast(),
                (&raw mut block_histograms_pointer).cast(),
            ],
        )
        .and_then(|()| {
            self.launch_kernel(
                device,
                stream,
                scan_launch,
                &mut [
                    (&raw mut block_histograms_pointer).cast(),
                    (&raw mut block_count_argument).cast(),
                    (&raw mut expert_count_argument).cast(),
                    (&raw mut tile_experts_pointer).cast(),
                    (&raw mut tile_first_rows_pointer).cast(),
                    (&raw mut tile_row_counts_pointer).cast(),
                    (&raw mut tile_count_pointer).cast(),
                ],
            )
        })
        .and_then(|()| {
            self.launch_kernel(
                device,
                stream,
                scatter_launch,
                &mut [
                    (&raw mut token_experts_pointer).cast(),
                    (&raw mut token_count_argument).cast(),
                    (&raw mut experts_per_token_argument).cast(),
                    (&raw mut expert_count_argument).cast(),
                    (&raw mut block_histograms_pointer).cast(),
                    (&raw mut grouped_row_token_indices_pointer).cast(),
                    (&raw mut assignment_grouped_row_indices_pointer).cast(),
                ],
            )
        })
    }

    fn launch_kernel(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), RoutedExpertsKernelsError> {
        self.kernels
            .launch_on_optional_stream(device, stream, planned, kernel_parameters)
            .map_err(RoutedExpertsKernelsError::KernelNotRun)
    }

    fn launch_nvfp4_expert_gate_up_swiglu_quantize_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        Nvfp4ExpertGateUpSwigluQuantizeRows {
            token_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: input_packed,
                    block_scale_rows: input_scales,
                },
            grouped_row_token_indices,
            weights:
                Nvfp4ExpertWeights {
                    packed_rows,
                    block_scale_rows,
                    accumulator_scales,
                    ..
                },
            expert_down_input_global_scales,
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
            input_row_bytes,
            intermediate_row_bytes,
            quantized_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows: output_packed,
                    block_scale_rows: output_scales,
                },
            ..
        }: Nvfp4ExpertGateUpSwigluQuantizeRows,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let mut input_packed_pointer = input_packed.device_pointer;
        let mut input_scales_pointer = input_scales.device_pointer;
        let mut grouped_row_token_indices_pointer = grouped_row_token_indices.device_pointer;
        let mut weight_packed_pointer = packed_rows.device_pointer;
        let mut weight_scales_pointer = block_scale_rows.device_pointer;
        let mut accumulator_scales_pointer = accumulator_scales.device_pointer;
        let mut down_input_global_scales_pointer = expert_down_input_global_scales.device_pointer;
        let mut tile_experts_pointer = tile_experts.device_pointer;
        let mut tile_first_rows_pointer = tile_first_rows.device_pointer;
        let mut tile_row_counts_pointer = tile_row_counts.device_pointer;
        let mut tile_count_pointer = tile_count.device_pointer;
        let mut input_column_count_argument = input_row_bytes.columns().get();
        let mut intermediate_column_count_argument = intermediate_row_bytes.columns().get();
        let mut output_packed_pointer = output_packed.device_pointer;
        let mut output_scales_pointer = output_scales.device_pointer;

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut input_packed_pointer).cast(),
                (&raw mut input_scales_pointer).cast(),
                (&raw mut grouped_row_token_indices_pointer).cast(),
                (&raw mut weight_packed_pointer).cast(),
                (&raw mut weight_scales_pointer).cast(),
                (&raw mut accumulator_scales_pointer).cast(),
                (&raw mut down_input_global_scales_pointer).cast(),
                (&raw mut tile_experts_pointer).cast(),
                (&raw mut tile_first_rows_pointer).cast(),
                (&raw mut tile_row_counts_pointer).cast(),
                (&raw mut tile_count_pointer).cast(),
                (&raw mut input_column_count_argument).cast(),
                (&raw mut intermediate_column_count_argument).cast(),
                (&raw mut output_packed_pointer).cast(),
                (&raw mut output_scales_pointer).cast(),
            ],
        )
    }

    fn launch_nvfp4_expert_linear_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: Nvfp4ExpertLinearRows,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        if arguments.supports_tma() {
            return self.launch_nvfp4_expert_linear_rows_tma(device, stream, arguments, planned);
        }

        let Nvfp4ExpertLinearRows {
            input_rows,
            weights:
                Nvfp4ExpertWeights {
                    packed_rows,
                    block_scale_rows,
                    accumulator_scales,
                    output_columns_per_accumulator_scale,
                },
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
            input_row_bytes,
            output_column_count,
            output_rows,
            ..
        } = arguments;
        let input_column_count = input_row_bytes.columns();
        let Nvfp4ActivationRowsAndBlockScales {
            packed_code_rows,
            block_scale_rows: input_block_scale_rows,
        } = match input_rows {
            Nvfp4ExpertInputRows::GroupedRows(grouped_rows) => grouped_rows,
            Nvfp4ExpertInputRows::TokenRows { token_rows, .. } => token_rows,
        };
        let mut packed_input_rows_pointer = packed_code_rows.device_pointer;
        let mut input_block_scale_rows_pointer = input_block_scale_rows.device_pointer;
        let mut packed_rows_pointer = packed_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;
        let mut accumulator_scales_pointer = accumulator_scales.device_pointer;
        let mut output_columns_per_accumulator_scale_argument =
            output_columns_per_accumulator_scale.get();
        let mut tile_experts_pointer = tile_experts.device_pointer;
        let mut tile_first_rows_pointer = tile_first_rows.device_pointer;
        let mut tile_row_counts_pointer = tile_row_counts.device_pointer;
        let mut tile_count_pointer = tile_count.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        match input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => self.launch_kernel(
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
                    (&raw mut tile_experts_pointer).cast(),
                    (&raw mut tile_first_rows_pointer).cast(),
                    (&raw mut tile_row_counts_pointer).cast(),
                    (&raw mut tile_count_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            ),
            Nvfp4ExpertInputRows::TokenRows {
                grouped_row_token_indices,
                ..
            } => {
                let mut grouped_row_token_indices_pointer =
                    grouped_row_token_indices.device_pointer;
                self.launch_kernel(
                    device,
                    stream,
                    planned,
                    &mut [
                        (&raw mut packed_input_rows_pointer).cast(),
                        (&raw mut input_block_scale_rows_pointer).cast(),
                        (&raw mut grouped_row_token_indices_pointer).cast(),
                        (&raw mut packed_rows_pointer).cast(),
                        (&raw mut block_scale_rows_pointer).cast(),
                        (&raw mut accumulator_scales_pointer).cast(),
                        (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                        (&raw mut tile_experts_pointer).cast(),
                        (&raw mut tile_first_rows_pointer).cast(),
                        (&raw mut tile_row_counts_pointer).cast(),
                        (&raw mut tile_count_pointer).cast(),
                        (&raw mut input_column_count_argument).cast(),
                        (&raw mut output_column_count_argument).cast(),
                        (&raw mut output_rows_pointer).cast(),
                    ],
                )
            }
        }
    }

    fn launch_nvfp4_expert_linear_rows_tma(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        arguments: Nvfp4ExpertLinearRows,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let Nvfp4ExpertLinearRows {
            input_rows,
            weights:
                Nvfp4ExpertWeights {
                    accumulator_scales,
                    output_columns_per_accumulator_scale,
                    ..
                },
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
            input_row_bytes,
            output_column_count,
            output_rows,
            ..
        } = arguments;
        let mut accumulator_scales_pointer = accumulator_scales.device_pointer;
        let mut output_columns_per_accumulator_scale_argument =
            output_columns_per_accumulator_scale.get();
        let mut tile_experts_pointer = tile_experts.device_pointer;
        let mut tile_first_rows_pointer = tile_first_rows.device_pointer;
        let mut tile_row_counts_pointer = tile_row_counts.device_pointer;
        let mut tile_count_pointer = tile_count.device_pointer;
        let mut input_column_count_argument = input_row_bytes.columns().get();
        let mut output_column_count_argument = output_column_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        match input_rows {
            Nvfp4ExpertInputRows::GroupedRows(_) => {
                arguments.input_tensor_maps().and_then(|mut input_maps| {
                    arguments.weight_tensor_maps().and_then(|mut weight_maps| {
                        self.launch_kernel(
                            device,
                            stream,
                            planned,
                            &mut [
                                (&raw mut input_maps).cast(),
                                (&raw mut weight_maps).cast(),
                                (&raw mut accumulator_scales_pointer).cast(),
                                (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                                (&raw mut tile_experts_pointer).cast(),
                                (&raw mut tile_first_rows_pointer).cast(),
                                (&raw mut tile_row_counts_pointer).cast(),
                                (&raw mut tile_count_pointer).cast(),
                                (&raw mut input_column_count_argument).cast(),
                                (&raw mut output_column_count_argument).cast(),
                                (&raw mut output_rows_pointer).cast(),
                            ],
                        )
                    })
                })
            }
            Nvfp4ExpertInputRows::TokenRows {
                token_rows:
                    Nvfp4ActivationRowsAndBlockScales {
                        packed_code_rows,
                        block_scale_rows: input_block_scale_rows,
                    },
                grouped_row_token_indices,
                ..
            } => {
                let mut packed_input_rows_pointer = packed_code_rows.device_pointer;
                let mut input_block_scale_rows_pointer = input_block_scale_rows.device_pointer;
                let mut grouped_row_token_indices_pointer =
                    grouped_row_token_indices.device_pointer;
                arguments.weight_tensor_maps().and_then(|mut weight_maps| {
                    self.launch_kernel(
                        device,
                        stream,
                        planned,
                        &mut [
                            (&raw mut packed_input_rows_pointer).cast(),
                            (&raw mut input_block_scale_rows_pointer).cast(),
                            (&raw mut grouped_row_token_indices_pointer).cast(),
                            (&raw mut weight_maps).cast(),
                            (&raw mut accumulator_scales_pointer).cast(),
                            (&raw mut output_columns_per_accumulator_scale_argument).cast(),
                            (&raw mut tile_experts_pointer).cast(),
                            (&raw mut tile_first_rows_pointer).cast(),
                            (&raw mut tile_row_counts_pointer).cast(),
                            (&raw mut tile_count_pointer).cast(),
                            (&raw mut input_column_count_argument).cast(),
                            (&raw mut output_column_count_argument).cast(),
                            (&raw mut output_rows_pointer).cast(),
                        ],
                    )
                })
            }
        }
    }

    fn launch_on_optional_stream(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        launch: &RoutedExpertsLaunch,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        match *launch {
            RoutedExpertsLaunch::CombineExpertOutputs(arguments) => {
                self.launch_combine_expert_outputs(device, stream, arguments, planned)
            }
            RoutedExpertsLaunch::GroupExpertAssignments(arguments) => {
                self.launch_group_expert_assignments(device, stream, arguments, planned)
            }
            RoutedExpertsLaunch::Nvfp4ExpertGateUpSwigluQuantizeRows(arguments) => self
                .launch_nvfp4_expert_gate_up_swiglu_quantize_rows(
                    device, stream, arguments, planned,
                ),
            RoutedExpertsLaunch::Nvfp4ExpertLinearRows(arguments) => {
                self.launch_nvfp4_expert_linear_rows(device, stream, arguments, planned)
            }
            RoutedExpertsLaunch::RouteTokens(arguments) => {
                self.launch_route_tokens(device, stream, arguments, planned)
            }
            RoutedExpertsLaunch::SwigluAndQuantizeNvfp4GroupedRows(arguments) => self
                .launch_swiglu_and_quantize_nvfp4_grouped_rows(device, stream, arguments, planned),
        }
    }

    fn launch_route_tokens(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        RouteTokens {
            router_logits:
                TokenRowColumns {
                    rows: router_logits,
                    row_column_count: router_logit_row_column_count,
                    first_column: first_router_logit_column,
                },
            shared_expert_gate_logits:
                TokenRowColumns {
                    rows: shared_expert_gate_logits,
                    row_column_count: shared_expert_gate_logit_row_column_count,
                    first_column: shared_expert_gate_logit_column,
                },
            routing:
                ExpertRouting {
                    expert_count,
                    experts_per_token,
                },
            token_count,
            token_experts,
            token_expert_routing_weights,
        }: RouteTokens,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let mut router_logits_pointer = router_logits.device_pointer;
        let mut router_logit_row_column_count_argument = router_logit_row_column_count.get();
        let mut first_router_logit_column_argument = first_router_logit_column;
        let mut shared_expert_gate_logits_pointer = shared_expert_gate_logits.device_pointer;
        let mut shared_expert_gate_logit_columns = [
            shared_expert_gate_logit_row_column_count.get(),
            shared_expert_gate_logit_column,
        ];
        let [
            shared_expert_gate_logit_row_column_count_argument,
            shared_expert_gate_logit_column_argument,
        ] = &mut shared_expert_gate_logit_columns;
        let mut expert_count_argument = expert_count.get();
        let mut experts_per_token_argument = experts_per_token.get();
        let mut token_count_argument = token_count.get();
        let mut token_experts_pointer = token_experts.device_pointer;
        let mut token_expert_routing_weights_pointer = token_expert_routing_weights.device_pointer;

        self.launch_kernel(
            device,
            stream,
            planned,
            &mut [
                (&raw mut router_logits_pointer).cast(),
                (&raw mut router_logit_row_column_count_argument).cast(),
                (&raw mut first_router_logit_column_argument).cast(),
                (&raw mut shared_expert_gate_logits_pointer).cast(),
                ptr::from_mut(shared_expert_gate_logit_row_column_count_argument).cast(),
                ptr::from_mut(shared_expert_gate_logit_column_argument).cast(),
                (&raw mut expert_count_argument).cast(),
                (&raw mut experts_per_token_argument).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut token_experts_pointer).cast(),
                (&raw mut token_expert_routing_weights_pointer).cast(),
            ],
        )
    }

    fn launch_swiglu_and_quantize_nvfp4_grouped_rows(
        &self,
        device: &CudaDevice,
        stream: Option<&CudaStream>,
        SwigluAndQuantizeNvfp4GroupedRows {
            gate,
            up,
            row_bytes,
            expert_down_input_global_scales,
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
            quantized_rows:
                Nvfp4ActivationRowsAndBlockScales {
                    packed_code_rows,
                    block_scale_rows,
                },
            ..
        }: SwigluAndQuantizeNvfp4GroupedRows,
        planned: PlannedKernelLaunch<RoutedExpertsKernel>,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let column_count = row_bytes.columns();

        let mut gate_rows_pointer = gate.rows.device_pointer;
        let mut up_rows_pointer = up.rows.device_pointer;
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
        let mut expert_input_global_scales_pointer = expert_down_input_global_scales.device_pointer;
        let mut tile_experts_pointer = tile_experts.device_pointer;
        let mut tile_first_rows_pointer = tile_first_rows.device_pointer;
        let mut tile_row_counts_pointer = tile_row_counts.device_pointer;
        let mut tile_count_pointer = tile_count.device_pointer;
        let mut packed_code_rows_pointer = packed_code_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;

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
                (&raw mut expert_input_global_scales_pointer).cast(),
                (&raw mut tile_experts_pointer).cast(),
                (&raw mut tile_first_rows_pointer).cast(),
                (&raw mut tile_row_counts_pointer).cast(),
                (&raw mut tile_count_pointer).cast(),
                (&raw mut packed_code_rows_pointer).cast(),
                (&raw mut block_scale_rows_pointer).cast(),
            ],
        )
    }

    fn validate_then_launch_and_await(
        &self,
        device: &CudaDevice,
        launch: &RoutedExpertsLaunch,
    ) -> Result<(), RoutedExpertsKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape, self.multiprocessor_count);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch(device, launch, planned))
            .and_then(|()| {
                LoadedCudaKernelFamily::await_kernel(device, planned.kernel)
                    .map_err(RoutedExpertsKernelsError::KernelNotRun)
            })
    }
}
