use std::ffi::c_char;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::num::NonZeroU32;
use std::ptr;

use mist_cuda_device_region::checked_region_byte_count::checked_region_byte_count;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_status::CudaStatus;

use crate::add_elements::AddElements;
use crate::attend_heads::AttendHeads;
use crate::buffer_requirement::BufferRequirement;
use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::convolution_states::ConvolutionStates;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::delta_rule_gate_parameters::DeltaRuleGateParameters;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::gather_embedding_rows::GatherEmbeddingRows;
use crate::gather_kernel::GatherKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;
use crate::key_value_slots::KeyValueSlots;
use crate::l2_normalize_rows::L2NormalizeRows;
use crate::launch_shape::LaunchShape;
use crate::linear_rows::LinearRows;
use crate::loaded_kernel::LoadedKernel;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::projection_kernel::ProjectionKernel;
use crate::rms_norm_rows::RmsNormRows;
use crate::rotate_heads::RotateHeads;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::state_slot_sequences::StateSlotSequences;
use crate::swiglu_elements::SwigluElements;
use crate::token_key_ranges::TokenKeyRanges;
use crate::write_key_value_slots::WriteKeyValueSlots;

const MAX_GRID_BLOCK_COUNT_Y: c_uint = 65_535;
const MAX_THREADS_PER_BLOCK: c_uint = 1024;
const THREADS_PER_WARP: c_uint = 32;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuCtxSynchronize"]
    fn cu_ctx_synchronize() -> c_uint;
    #[link_name = "cuLaunchKernel"]
    fn cu_launch_kernel(
        function: *mut c_void,
        grid_dimension_x: c_uint,
        grid_dimension_y: c_uint,
        grid_dimension_z: c_uint,
        block_dimension_x: c_uint,
        block_dimension_y: c_uint,
        block_dimension_z: c_uint,
        shared_memory_bytes: c_uint,
        stream: *mut c_void,
        kernel_parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_uint;
    #[link_name = "cuModuleGetFunction"]
    fn cu_module_get_function(
        function: *mut *mut c_void,
        module: *mut c_void,
        name: *const c_char,
    ) -> c_uint;
    #[link_name = "cuModuleLoadData"]
    fn cu_module_load_data(module: *mut *mut c_void, image: *const c_void) -> c_uint;
    #[link_name = "cuModuleUnload"]
    fn cu_module_unload(module: *mut c_void) -> c_uint;
}

#[derive(Debug)]
pub struct CudaKernels {
    device: CudaDevice,
    loaded_kernels: Vec<LoadedKernel>,
}

impl CudaKernels {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current, of a module the driver does not load or of a kernel function missing from it.
    pub fn load(device: CudaDevice) -> Result<Self, CudaKernelsError> {
        device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                CudaKernel::all()
                    .into_iter()
                    .map(Self::load_kernel)
                    .collect::<Result<Vec<LoadedKernel>, CudaKernelsError>>()
            })
            .map(|loaded_kernels| Self {
                device,
                loaded_kernels,
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its elements, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn add_elements(
        &self,
        AddElements {
            left,
            right,
            element_count,
            output,
        }: AddElements<'_>,
    ) -> Result<(), CudaKernelsError> {
        self.element_pair(
            CudaKernel::AddElements,
            [left, right, output],
            element_count,
            [
                KernelBufferArgument::AddElementsLeft,
                KernelBufferArgument::AddElementsRight,
                KernelBufferArgument::AddElementsOutput,
            ],
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a head shape the launch cannot take, of query heads that do not divide among the key-value heads, of a buffer too small for its tokens, slots or page table, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete, which includes a page table entry or slot past its buffer.
    pub fn attend_heads(&self, attend_heads: AttendHeads<'_>) -> Result<(), CudaKernelsError> {
        Self::ensure_attention_shape(&attend_heads)
            .and_then(|()| Self::ensure_attention_buffers(&attend_heads))
            .and_then(|()| self.launch_attend_heads(attend_heads))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of channels that need more blocks than the grid allows, of a buffer too small for its tokens, channels, sequences or states, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete, which includes a sequence's tokens or state slot past their buffers.
    pub fn causal_convolve_channels(
        &self,
        causal_convolve_channels: CausalConvolveChannels<'_>,
    ) -> Result<(), CudaKernelsError> {
        let CausalConvolveChannels {
            inputs,
            channel_kernels,
            token_count,
            sequences:
                StateSlotSequences {
                    token_starts,
                    token_counts,
                    state_slots,
                    sequence_count,
                },
            states:
                ConvolutionStates {
                    states,
                    state_slot_count,
                    channel_count,
                    kernel_size,
                },
            outputs,
        } = causal_convolve_channels;
        let [
            token_count,
            state_slot_count,
            channel_count,
            kernel_size,
            sequence_count,
        ] = [
            token_count.get(),
            state_slot_count.get(),
            channel_count.get(),
            kernel_size.get(),
            sequence_count.get(),
        ];
        let threads_per_block = channel_count.min(MAX_THREADS_PER_BLOCK);
        let channel_block_count = channel_count.div_ceil(threads_per_block);
        let activation_byte_count =
            checked_region_byte_count(&[token_count, channel_count], size_of::<u16>());
        let sequence_byte_count = checked_region_byte_count(&[sequence_count], size_of::<u32>());

        (channel_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(
                CudaKernelsError::CausalConvolveChannelsChannelBlocksPastGridLimit {
                    channel_block_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
            .and_then(|()| {
                Self::ensure_buffers_hold(&[
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsInputs,
                        allocation: inputs,
                        required_byte_count: activation_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsOutputs,
                        allocation: outputs,
                        required_byte_count: activation_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsChannelKernels,
                        allocation: channel_kernels,
                        required_byte_count: checked_region_byte_count(
                            &[channel_count, kernel_size],
                            size_of::<f64>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceTokenStarts,
                        allocation: token_starts,
                        required_byte_count: sequence_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceTokenCounts,
                        allocation: token_counts,
                        required_byte_count: sequence_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsSequenceStateSlots,
                        allocation: state_slots,
                        required_byte_count: sequence_byte_count,
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::CausalConvolveChannelsStates,
                        allocation: states,
                        required_byte_count: checked_region_byte_count(
                            &[
                                state_slot_count,
                                kernel_size.saturating_sub(1),
                                channel_count,
                            ],
                            size_of::<f32>(),
                        ),
                    },
                ])
            })
            .and_then(|()| self.launch_causal_convolve_channels(causal_convolve_channels))
    }

    #[must_use]
    pub const fn device(&self) -> &CudaDevice {
        &self.device
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, F32 weight or F32 logits, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn f32_weight_logit_rows(
        &self,
        f32_weight_logit_rows: LinearRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        self.project_rows(
            ProjectionKernel {
                kernel: CudaKernel::F32WeightLogitRows,
                weight_element_bytes: size_of::<f32>(),
                output_element_bytes: size_of::<f32>(),
                input_rows_argument: KernelBufferArgument::F32WeightLogitRowsInputRows,
                weight_argument: KernelBufferArgument::F32WeightLogitRowsWeight,
                output_rows_argument: KernelBufferArgument::F32WeightLogitRowsOutputRows,
            },
            f32_weight_logit_rows,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a head shape the launch cannot take, of value heads that do not divide among the query-key heads, of a buffer too small for its tokens, heads, sequences or states, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete, which includes a sequence's tokens or state slot past their buffers.
    pub fn gated_delta_rule_heads(
        &self,
        gated_delta_rule_heads: GatedDeltaRuleHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        Self::ensure_delta_rule_shape(&gated_delta_rule_heads)
            .and_then(|()| Self::ensure_delta_rule_buffers(&gated_delta_rule_heads))
            .and_then(|()| self.launch_gated_delta_rule_heads(gated_delta_rule_heads))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, gates or scale, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn gated_rms_norm_rows(
        &self,
        GatedRmsNormRows {
            input_rows,
            gate_rows,
            scale,
            epsilon,
            row_count,
            column_count,
            output_rows,
        }: GatedRmsNormRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        let [row_count, column_count] = [row_count.get(), column_count.get()];
        let rows_byte_count =
            checked_region_byte_count(&[row_count, column_count], size_of::<u16>());

        Self::ensure_buffers_hold(&[
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsInputRows,
                allocation: input_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsGateRows,
                allocation: gate_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsOutputRows,
                allocation: output_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedRmsNormRowsScale,
                allocation: scale,
                required_byte_count: checked_region_byte_count(&[column_count], size_of::<f32>()),
            },
        ])
        .and_then(|()| {
            let mut input_rows_pointer = input_rows.device_pointer;
            let mut gate_rows_pointer = gate_rows.device_pointer;
            let mut scale_pointer = scale.device_pointer;
            let mut epsilon_argument = epsilon;
            let mut column_count_argument = column_count;
            let mut output_rows_pointer = output_rows.device_pointer;

            self.launch(
                CudaKernel::GatedRmsNormRows,
                LaunchShape {
                    block_count_x: row_count,
                    block_count_y: 1,
                    threads_per_block: Self::whole_warp_threads(column_count),
                },
                &mut [
                    (&raw mut input_rows_pointer).cast(),
                    (&raw mut gate_rows_pointer).cast(),
                    (&raw mut scale_pointer).cast(),
                    (&raw mut epsilon_argument).cast(),
                    (&raw mut column_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows or token ids, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete, which includes a token id past the embedding rows.
    pub fn gather_embedding_rows(
        &self,
        gather_embedding_rows: GatherEmbeddingRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        self.gather_rows(
            GatherKernel {
                kernel: CudaKernel::GatherEmbeddingRows,
                embedding_element_bytes: size_of::<u16>(),
                embedding_rows_argument: KernelBufferArgument::GatherEmbeddingRowsEmbeddingRows,
                token_ids_argument: KernelBufferArgument::GatherEmbeddingRowsTokenIds,
                gathered_rows_argument: KernelBufferArgument::GatherEmbeddingRowsGatheredRows,
            },
            gather_embedding_rows,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its F32 rows or token ids, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete, which includes a token id past the embedding rows.
    pub fn gather_f32_embedding_rows(
        &self,
        gather_f32_embedding_rows: GatherEmbeddingRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        self.gather_rows(
            GatherKernel {
                kernel: CudaKernel::GatherF32EmbeddingRows,
                embedding_element_bytes: size_of::<f32>(),
                embedding_rows_argument: KernelBufferArgument::GatherF32EmbeddingRowsEmbeddingRows,
                token_ids_argument: KernelBufferArgument::GatherF32EmbeddingRowsTokenIds,
                gathered_rows_argument: KernelBufferArgument::GatherF32EmbeddingRowsGatheredRows,
            },
            gather_f32_embedding_rows,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn l2_normalize_rows(
        &self,
        L2NormalizeRows {
            input_rows,
            row_count,
            column_count,
            epsilon,
            scale,
            output_rows,
        }: L2NormalizeRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        let [row_count, column_count] = [row_count.get(), column_count.get()];
        let rows_byte_count =
            checked_region_byte_count(&[row_count, column_count], size_of::<u16>());

        Self::ensure_buffers_hold(&[
            BufferRequirement {
                argument: KernelBufferArgument::L2NormalizeRowsInputRows,
                allocation: input_rows,
                required_byte_count: rows_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::L2NormalizeRowsOutputRows,
                allocation: output_rows,
                required_byte_count: rows_byte_count,
            },
        ])
        .and_then(|()| {
            let mut input_rows_pointer = input_rows.device_pointer;
            let mut epsilon_argument = epsilon;
            let mut scale_argument = scale;
            let mut column_count_argument = column_count;
            let mut output_rows_pointer = output_rows.device_pointer;

            self.launch(
                CudaKernel::L2NormalizeRows,
                LaunchShape {
                    block_count_x: row_count,
                    block_count_y: 1,
                    threads_per_block: Self::whole_warp_threads(column_count),
                },
                &mut [
                    (&raw mut input_rows_pointer).cast(),
                    (&raw mut epsilon_argument).cast(),
                    (&raw mut scale_argument).cast(),
                    (&raw mut column_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows or weight, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn linear_rows(&self, linear_rows: LinearRows<'_>) -> Result<(), CudaKernelsError> {
        self.project_rows(
            ProjectionKernel {
                kernel: CudaKernel::LinearRows,
                weight_element_bytes: size_of::<u16>(),
                output_element_bytes: size_of::<u16>(),
                input_rows_argument: KernelBufferArgument::LinearRowsInputRows,
                weight_argument: KernelBufferArgument::LinearRowsWeight,
                output_rows_argument: KernelBufferArgument::LinearRowsOutputRows,
            },
            linear_rows,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, weight or F32 logits, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn logit_rows(&self, logit_rows: LinearRows<'_>) -> Result<(), CudaKernelsError> {
        self.project_rows(
            ProjectionKernel {
                kernel: CudaKernel::LogitRows,
                weight_element_bytes: size_of::<u16>(),
                output_element_bytes: size_of::<f32>(),
                input_rows_argument: KernelBufferArgument::LogitRowsInputRows,
                weight_argument: KernelBufferArgument::LogitRowsWeight,
                output_rows_argument: KernelBufferArgument::LogitRowsOutputRows,
            },
            logit_rows,
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of a buffer smaller than its rows, or of a kernel that cannot be launched or does not complete.
    pub fn low_rank_updated_linear_rows(
        &self,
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
        }: LowRankUpdatedLinearRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        let kernel = CudaKernel::LowRankUpdatedLinearRows;
        let [row_count, input_column_count, output_column_count, rank] = [
            row_count.get(),
            input_column_count.get(),
            output_column_count.get(),
            rank.get(),
        ];

        Self::projection_launch_shape(kernel, row_count, output_column_count)
            .and_then(|launch_shape| {
                Self::ensure_buffers_hold(&[
                    BufferRequirement {
                        argument: KernelBufferArgument::LowRankUpdatedLinearRowsInputRows,
                        allocation: input_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, input_column_count],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::LowRankUpdatedLinearRowsWeight,
                        allocation: weight,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count, input_column_count],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::LowRankUpdatedLinearRowsLowRankRows,
                        allocation: low_rank_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, rank],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::LowRankUpdatedLinearRowsUpWeight,
                        allocation: up_weight,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count, rank],
                            size_of::<f32>(),
                        ),
                    },
                    BufferRequirement {
                        argument: KernelBufferArgument::LowRankUpdatedLinearRowsOutputRows,
                        allocation: output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, output_column_count],
                            size_of::<u16>(),
                        ),
                    },
                ])
                .map(|()| launch_shape)
            })
            .and_then(|launch_shape| {
                let mut input_rows_pointer = input_rows.device_pointer;
                let mut weight_pointer = weight.device_pointer;
                let mut low_rank_rows_pointer = low_rank_rows.device_pointer;
                let mut up_weight_pointer = up_weight.device_pointer;
                let mut scale_argument = scale;
                let mut input_column_count_argument = input_column_count;
                let mut output_column_count_argument = output_column_count;
                let mut rank_argument = rank;
                let mut output_rows_pointer = output_rows.device_pointer;

                self.launch(
                    kernel,
                    launch_shape,
                    &mut [
                        (&raw mut input_rows_pointer).cast(),
                        (&raw mut weight_pointer).cast(),
                        (&raw mut low_rank_rows_pointer).cast(),
                        (&raw mut up_weight_pointer).cast(),
                        (&raw mut scale_argument).cast(),
                        (&raw mut input_column_count_argument).cast(),
                        (&raw mut output_column_count_argument).cast(),
                        (&raw mut rank_argument).cast(),
                        (&raw mut output_rows_pointer).cast(),
                    ],
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows or weight, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn rms_norm_rows(
        &self,
        RmsNormRows {
            input_rows,
            scale,
            epsilon,
            row_count,
            column_count,
            output_rows,
        }: RmsNormRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        let rows_byte_count =
            checked_region_byte_count(&[row_count.get(), column_count.get()], size_of::<u16>());

        Self::ensure_buffer_holds(
            KernelBufferArgument::RmsNormRowsInputRows,
            input_rows,
            rows_byte_count,
        )
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::RmsNormRowsScale,
                scale,
                checked_region_byte_count(&[column_count.get()], size_of::<f32>()),
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::RmsNormRowsOutputRows,
                output_rows,
                rows_byte_count,
            )
        })
        .and_then(|()| {
            let mut input_rows_pointer = input_rows.device_pointer;
            let mut scale_pointer = scale.device_pointer;
            let mut epsilon = epsilon;
            let mut column_count = column_count.get();
            let mut output_rows_pointer = output_rows.device_pointer;

            self.launch(
                CudaKernel::RmsNormRows,
                LaunchShape {
                    block_count_x: row_count.get(),
                    block_count_y: 1,
                    threads_per_block: column_count
                        .min(MAX_THREADS_PER_BLOCK)
                        .next_multiple_of(THREADS_PER_WARP),
                },
                &mut [
                    (&raw mut input_rows_pointer).cast(),
                    (&raw mut scale_pointer).cast(),
                    (&raw mut epsilon).cast(),
                    (&raw mut column_count).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of heads or rotated pairs past the launch limits, of rotated columns past a head, of a buffer too small for its heads, positions or frequencies, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn rotate_heads(
        &self,
        RotateHeads {
            heads,
            positions,
            inverse_frequencies,
            token_count,
            head_count,
            head_column_count,
            rotated_pair_count,
        }: RotateHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let token_count = token_count.get();
        let head_count = head_count.get();
        let head_column_count = head_column_count.get();
        let rotated_pair_count = rotated_pair_count.get();

        (head_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(())
            .ok_or(CudaKernelsError::RotateHeadsHeadCountPastGridLimit {
                head_count,
                max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
            })
            .and_then(|()| {
                (rotated_pair_count <= MAX_THREADS_PER_BLOCK)
                    .then_some(())
                    .ok_or(CudaKernelsError::RotateHeadsRotatedPairsPastBlockLimit {
                        rotated_pair_count,
                        max_threads_per_block: MAX_THREADS_PER_BLOCK,
                    })
            })
            .and_then(|()| {
                rotated_pair_count
                    .checked_mul(2)
                    .filter(|&rotated_column_count| rotated_column_count <= head_column_count)
                    .map(|_| ())
                    .ok_or(CudaKernelsError::RotateHeadsRotatedColumnsPastHead {
                        rotated_pair_count,
                        head_column_count,
                    })
            })
            .and_then(|()| {
                Self::ensure_buffer_holds(
                    KernelBufferArgument::RotateHeadsHeads,
                    heads,
                    checked_region_byte_count(
                        &[token_count, head_count, head_column_count],
                        size_of::<u16>(),
                    ),
                )
            })
            .and_then(|()| {
                Self::ensure_buffer_holds(
                    KernelBufferArgument::RotateHeadsPositions,
                    positions,
                    checked_region_byte_count(&[token_count], size_of::<u32>()),
                )
            })
            .and_then(|()| {
                Self::ensure_buffer_holds(
                    KernelBufferArgument::RotateHeadsInverseFrequencies,
                    inverse_frequencies,
                    checked_region_byte_count(&[rotated_pair_count], size_of::<f64>()),
                )
            })
            .and_then(|()| {
                let mut heads_pointer = heads.device_pointer;
                let mut positions_pointer = positions.device_pointer;
                let mut inverse_frequencies_pointer = inverse_frequencies.device_pointer;
                let mut head_column_count_argument = head_column_count;
                let mut rotated_pair_count_argument = rotated_pair_count;

                self.launch(
                    CudaKernel::RotateHeads,
                    LaunchShape {
                        block_count_x: token_count,
                        block_count_y: head_count,
                        threads_per_block: rotated_pair_count,
                    },
                    &mut [
                        (&raw mut heads_pointer).cast(),
                        (&raw mut positions_pointer).cast(),
                        (&raw mut inverse_frequencies_pointer).cast(),
                        (&raw mut head_column_count_argument).cast(),
                        (&raw mut rotated_pair_count_argument).cast(),
                    ],
                )
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its elements, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn sigmoid_gate_elements(
        &self,
        SigmoidGateElements {
            values,
            gates,
            element_count,
            output,
        }: SigmoidGateElements<'_>,
    ) -> Result<(), CudaKernelsError> {
        self.element_pair(
            CudaKernel::SigmoidGateElements,
            [values, gates, output],
            element_count,
            [
                KernelBufferArgument::SigmoidGateElementsValues,
                KernelBufferArgument::SigmoidGateElementsGates,
                KernelBufferArgument::SigmoidGateElementsOutput,
            ],
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its elements, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete.
    pub fn swiglu_elements(
        &self,
        SwigluElements {
            gate,
            up,
            element_count,
            output,
        }: SwigluElements<'_>,
    ) -> Result<(), CudaKernelsError> {
        self.element_pair(
            CudaKernel::SwigluElements,
            [gate, up, output],
            element_count,
            [
                KernelBufferArgument::SwigluElementsGate,
                KernelBufferArgument::SwigluElementsUp,
                KernelBufferArgument::SwigluElementsOutput,
            ],
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current or of a module the driver does not unload.
    pub fn unload(self) -> Result<CudaDevice, CudaKernelsError> {
        self.device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| self.loaded_kernels.iter().try_for_each(Self::unload_kernel))
            .map(|()| self.device)
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its tokens or slots, of a context that cannot be made current, or of a kernel that cannot be launched or does not complete, which includes a token slot past the slots.
    pub fn write_key_value_slots(
        &self,
        WriteKeyValueSlots {
            new_keys,
            new_values,
            token_slots,
            token_count,
            key_value_slots:
                KeyValueSlots {
                    key_slots,
                    value_slots,
                    slot_count,
                    key_value_head_count,
                    head_dimension,
                    ..
                },
        }: WriteKeyValueSlots<'_>,
    ) -> Result<(), CudaKernelsError> {
        let token_count = token_count.get();
        let slot_count = slot_count.get();
        let slot_element_count = key_value_head_count
            .get()
            .saturating_mul(head_dimension.get());
        let new_byte_count =
            checked_region_byte_count(&[token_count, slot_element_count], size_of::<u16>());
        let slot_byte_count =
            checked_region_byte_count(&[slot_count, slot_element_count], size_of::<u16>());

        Self::ensure_buffer_holds(
            KernelBufferArgument::WriteKeyValueSlotsNewKeys,
            new_keys,
            new_byte_count,
        )
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::WriteKeyValueSlotsNewValues,
                new_values,
                new_byte_count,
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::WriteKeyValueSlotsTokenSlots,
                token_slots,
                checked_region_byte_count(&[token_count], size_of::<u32>()),
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::WriteKeyValueSlotsKeySlots,
                key_slots,
                slot_byte_count,
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::WriteKeyValueSlotsValueSlots,
                value_slots,
                slot_byte_count,
            )
        })
        .and_then(|()| {
            let mut new_keys_pointer = new_keys.device_pointer;
            let mut new_values_pointer = new_values.device_pointer;
            let mut token_slots_pointer = token_slots.device_pointer;
            let mut slot_count_argument = slot_count;
            let mut slot_element_count_argument = slot_element_count;
            let mut key_slots_pointer = key_slots.device_pointer;
            let mut value_slots_pointer = value_slots.device_pointer;

            self.launch(
                CudaKernel::WriteKeyValueSlots,
                LaunchShape {
                    block_count_x: token_count,
                    block_count_y: 1,
                    threads_per_block: slot_element_count.min(MAX_THREADS_PER_BLOCK),
                },
                &mut [
                    (&raw mut new_keys_pointer).cast(),
                    (&raw mut new_values_pointer).cast(),
                    (&raw mut token_slots_pointer).cast(),
                    (&raw mut slot_count_argument).cast(),
                    (&raw mut slot_element_count_argument).cast(),
                    (&raw mut key_slots_pointer).cast(),
                    (&raw mut value_slots_pointer).cast(),
                ],
            )
        })
    }

    fn element_pair(
        &self,
        kernel: CudaKernel,
        [first, second, output]: [&CudaDeviceRegion; 3],
        element_count: NonZeroU32,
        [first_argument, second_argument, output_argument]: [KernelBufferArgument; 3],
    ) -> Result<(), CudaKernelsError> {
        let element_count = element_count.get();
        let byte_count = checked_region_byte_count(&[element_count], size_of::<u16>());

        Self::ensure_buffers_hold(&[
            BufferRequirement {
                argument: first_argument,
                allocation: first,
                required_byte_count: byte_count,
            },
            BufferRequirement {
                argument: second_argument,
                allocation: second,
                required_byte_count: byte_count,
            },
            BufferRequirement {
                argument: output_argument,
                allocation: output,
                required_byte_count: byte_count,
            },
        ])
        .and_then(|()| {
            let mut first_pointer = first.device_pointer;
            let mut second_pointer = second.device_pointer;
            let mut element_count_argument = element_count;
            let mut output_pointer = output.device_pointer;

            self.launch(
                kernel,
                LaunchShape {
                    block_count_x: element_count.div_ceil(MAX_THREADS_PER_BLOCK),
                    block_count_y: 1,
                    threads_per_block: element_count.min(MAX_THREADS_PER_BLOCK),
                },
                &mut [
                    (&raw mut first_pointer).cast(),
                    (&raw mut second_pointer).cast(),
                    (&raw mut element_count_argument).cast(),
                    (&raw mut output_pointer).cast(),
                ],
            )
        })
    }

    fn ensure_attention_buffers(
        &AttendHeads {
            queries,
            query_head_count,
            token_count,
            key_value_slots:
                KeyValueSlots {
                    key_slots,
                    value_slots,
                    slot_count,
                    key_value_head_count,
                    head_dimension,
                    ..
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
            output,
            ..
        }: &AttendHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let query_byte_count = checked_region_byte_count(
            &[
                token_count.get(),
                query_head_count.get(),
                head_dimension.get(),
            ],
            size_of::<u16>(),
        );
        let slot_byte_count = checked_region_byte_count(
            &[
                slot_count.get(),
                key_value_head_count.get(),
                head_dimension.get(),
            ],
            size_of::<u16>(),
        );
        let token_byte_count = checked_region_byte_count(&[token_count.get()], size_of::<u32>());

        Self::ensure_buffer_holds(
            KernelBufferArgument::AttendHeadsQueries,
            queries,
            query_byte_count,
        )
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::AttendHeadsOutput,
                output,
                query_byte_count,
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::AttendHeadsKeySlots,
                key_slots,
                slot_byte_count,
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::AttendHeadsValueSlots,
                value_slots,
                slot_byte_count,
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::AttendHeadsPageTable,
                page_table,
                checked_region_byte_count(&[page_table_entry_count.get()], size_of::<u32>()),
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::AttendHeadsTokenPageTableOffsets,
                token_page_table_offsets,
                token_byte_count,
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                KernelBufferArgument::AttendHeadsTokenPositions,
                token_positions,
                token_byte_count,
            )
        })
    }

    fn ensure_attention_shape(
        &AttendHeads {
            query_head_count,
            key_value_slots:
                KeyValueSlots {
                    key_value_head_count,
                    head_dimension,
                    ..
                },
            ..
        }: &AttendHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let query_head_count = query_head_count.get();
        let key_value_head_count = key_value_head_count.get();
        let head_dimension = head_dimension.get();

        (head_dimension <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(CudaKernelsError::AttendHeadsHeadDimensionPastBlockLimit {
                head_dimension,
                max_threads_per_block: MAX_THREADS_PER_BLOCK,
            })
            .and_then(|()| {
                head_dimension
                    .is_multiple_of(THREADS_PER_WARP)
                    .then_some(())
                    .ok_or(CudaKernelsError::AttendHeadsHeadDimensionNotWholeWarps {
                        head_dimension,
                        threads_per_warp: THREADS_PER_WARP,
                    })
            })
            .and_then(|()| {
                (query_head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(CudaKernelsError::AttendHeadsQueryHeadCountPastGridLimit {
                        query_head_count,
                        max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                    })
            })
            .and_then(|()| {
                query_head_count
                    .is_multiple_of(key_value_head_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::AttendHeadsQueryHeadsNotGroupedByKeyValueHeads {
                            query_head_count,
                            key_value_head_count,
                        },
                    )
            })
    }

    fn ensure_buffer_holds(
        buffer: KernelBufferArgument,
        &CudaDeviceRegion {
            byte_count: allocation_byte_count,
            ..
        }: &CudaDeviceRegion,
        required_byte_count: Option<usize>,
    ) -> Result<(), CudaKernelsError> {
        required_byte_count
            .ok_or(CudaKernelsError::KernelBufferRequiredByteCountOverflow { buffer })
            .and_then(|required_byte_count| {
                (required_byte_count <= allocation_byte_count)
                    .then_some(())
                    .ok_or(CudaKernelsError::KernelBufferTooSmall {
                        buffer,
                        required_byte_count,
                        allocation_byte_count,
                    })
            })
    }

    fn ensure_buffers_hold(requirements: &[BufferRequirement<'_>]) -> Result<(), CudaKernelsError> {
        requirements.iter().try_for_each(
            |&BufferRequirement {
                 argument,
                 allocation,
                 required_byte_count,
             }| Self::ensure_buffer_holds(argument, allocation, required_byte_count),
        )
    }

    fn ensure_delta_rule_buffers(
        &GatedDeltaRuleHeads {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values,
                    decay_inputs,
                    beta_inputs,
                    token_count,
                },
            gate_parameters: DeltaRuleGateParameters { a_logs, dt_biases },
            sequences:
                StateSlotSequences {
                    token_starts,
                    token_counts,
                    state_slots,
                    sequence_count,
                },
            states:
                DeltaRuleStates {
                    states,
                    state_slot_count,
                    value_head_count,
                    query_key_head_count,
                    key_dimension,
                    value_dimension,
                },
            outputs,
        }: &GatedDeltaRuleHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let [token_count, value_head_count, value_dimension] = [
            token_count.get(),
            value_head_count.get(),
            value_dimension.get(),
        ];
        let query_key_byte_count = checked_region_byte_count(
            &[token_count, query_key_head_count.get(), key_dimension.get()],
            size_of::<u16>(),
        );
        let value_byte_count = checked_region_byte_count(
            &[token_count, value_head_count, value_dimension],
            size_of::<u16>(),
        );
        let gate_input_byte_count =
            checked_region_byte_count(&[token_count, value_head_count], size_of::<u16>());
        let gate_parameter_byte_count =
            checked_region_byte_count(&[value_head_count], size_of::<f64>());
        let sequence_byte_count =
            checked_region_byte_count(&[sequence_count.get()], size_of::<u32>());
        let state_byte_count = checked_region_byte_count(
            &[
                state_slot_count.get(),
                value_head_count,
                key_dimension.get(),
                value_dimension,
            ],
            size_of::<f32>(),
        );

        Self::ensure_buffers_hold(&[
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsQueries,
                allocation: queries,
                required_byte_count: query_key_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsKeys,
                allocation: keys,
                required_byte_count: query_key_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsValues,
                allocation: values,
                required_byte_count: value_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsOutputs,
                allocation: outputs,
                required_byte_count: value_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsDecayInputs,
                allocation: decay_inputs,
                required_byte_count: gate_input_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsBetaInputs,
                allocation: beta_inputs,
                required_byte_count: gate_input_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsALogs,
                allocation: a_logs,
                required_byte_count: gate_parameter_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsDtBiases,
                allocation: dt_biases,
                required_byte_count: gate_parameter_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceTokenStarts,
                allocation: token_starts,
                required_byte_count: sequence_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceTokenCounts,
                allocation: token_counts,
                required_byte_count: sequence_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsSequenceStateSlots,
                allocation: state_slots,
                required_byte_count: sequence_byte_count,
            },
            BufferRequirement {
                argument: KernelBufferArgument::GatedDeltaRuleHeadsStates,
                allocation: states,
                required_byte_count: state_byte_count,
            },
        ])
    }

    fn ensure_delta_rule_shape(
        &GatedDeltaRuleHeads {
            states:
                DeltaRuleStates {
                    value_head_count,
                    query_key_head_count,
                    value_dimension,
                    ..
                },
            ..
        }: &GatedDeltaRuleHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let [value_head_count, query_key_head_count, value_dimension] = [
            value_head_count.get(),
            query_key_head_count.get(),
            value_dimension.get(),
        ];

        (value_dimension <= MAX_THREADS_PER_BLOCK)
            .then_some(())
            .ok_or(
                CudaKernelsError::GatedDeltaRuleHeadsValueDimensionPastBlockLimit {
                    value_dimension,
                    max_threads_per_block: MAX_THREADS_PER_BLOCK,
                },
            )
            .and_then(|()| {
                (value_head_count <= MAX_GRID_BLOCK_COUNT_Y)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsValueHeadCountPastGridLimit {
                            value_head_count,
                            max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                        },
                    )
            })
            .and_then(|()| {
                value_head_count
                    .is_multiple_of(query_key_head_count)
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::GatedDeltaRuleHeadsValueHeadsNotGroupedByQueryKeyHeads {
                            value_head_count,
                            query_key_head_count,
                        },
                    )
            })
    }

    fn gather_rows(
        &self,
        GatherKernel {
            kernel,
            embedding_element_bytes,
            embedding_rows_argument,
            token_ids_argument,
            gathered_rows_argument,
        }: GatherKernel,
        GatherEmbeddingRows {
            embedding_rows,
            embedding_row_count,
            column_count,
            token_ids,
            token_count,
            gathered_rows,
        }: GatherEmbeddingRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        Self::ensure_buffer_holds(
            embedding_rows_argument,
            embedding_rows,
            checked_region_byte_count(
                &[embedding_row_count, column_count.get()],
                embedding_element_bytes,
            ),
        )
        .and_then(|()| {
            Self::ensure_buffer_holds(
                token_ids_argument,
                token_ids,
                checked_region_byte_count(&[token_count.get()], size_of::<u32>()),
            )
        })
        .and_then(|()| {
            Self::ensure_buffer_holds(
                gathered_rows_argument,
                gathered_rows,
                checked_region_byte_count(
                    &[token_count.get(), column_count.get()],
                    size_of::<u16>(),
                ),
            )
        })
        .and_then(|()| {
            let mut embedding_rows_pointer = embedding_rows.device_pointer;
            let mut embedding_row_count = embedding_row_count;
            let mut column_count = column_count.get();
            let mut token_ids_pointer = token_ids.device_pointer;
            let mut gathered_rows_pointer = gathered_rows.device_pointer;

            self.launch(
                kernel,
                LaunchShape {
                    block_count_x: token_count.get(),
                    block_count_y: 1,
                    threads_per_block: column_count.min(MAX_THREADS_PER_BLOCK),
                },
                &mut [
                    (&raw mut embedding_rows_pointer).cast(),
                    (&raw mut embedding_row_count).cast(),
                    (&raw mut column_count).cast(),
                    (&raw mut token_ids_pointer).cast(),
                    (&raw mut gathered_rows_pointer).cast(),
                ],
            )
        })
    }

    fn launch(
        &self,
        kernel: CudaKernel,
        LaunchShape {
            block_count_x,
            block_count_y,
            threads_per_block,
        }: LaunchShape,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaKernelsError> {
        self.loaded_kernels
            .iter()
            .find(|&&LoadedKernel { kernel: loaded, .. }| loaded == kernel)
            .ok_or(CudaKernelsError::KernelNotLoaded { kernel })
            .and_then(|&LoadedKernel { function, .. }| {
                self.device
                    .make_current()
                    .map_err(CudaKernelsError::ContextNotMadeCurrent)
                    .and_then(|()| {
                        let status = CudaStatus {
                            code: unsafe {
                                cu_launch_kernel(
                                    function,
                                    block_count_x,
                                    block_count_y,
                                    1,
                                    threads_per_block,
                                    1,
                                    1,
                                    0,
                                    ptr::null_mut(),
                                    kernel_parameters.as_mut_ptr(),
                                    ptr::null_mut(),
                                )
                            },
                        };

                        status
                            .is_success()
                            .then_some(())
                            .ok_or(CudaKernelsError::KernelNotLaunched { kernel, status })
                    })
                    .and_then(|()| {
                        let status = CudaStatus {
                            code: unsafe { cu_ctx_synchronize() },
                        };

                        status
                            .is_success()
                            .then_some(())
                            .ok_or(CudaKernelsError::KernelNotCompleted { kernel, status })
                    })
            })
    }

    fn launch_attend_heads(
        &self,
        AttendHeads {
            queries,
            query_head_count,
            token_count,
            key_value_slots:
                KeyValueSlots {
                    key_slots,
                    value_slots,
                    slot_count,
                    tokens_per_page,
                    key_value_head_count,
                    head_dimension,
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
            scale,
            output,
        }: AttendHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let mut queries_pointer = queries.device_pointer;
        let mut key_slots_pointer = key_slots.device_pointer;
        let mut value_slots_pointer = value_slots.device_pointer;
        let mut page_table_pointer = page_table.device_pointer;
        let mut page_table_entry_count_argument = page_table_entry_count.get();
        let mut token_page_table_offsets_pointer = token_page_table_offsets.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut tokens_per_page_argument = tokens_per_page.get();
        let mut slot_count_argument = slot_count.get();
        let mut key_value_head_count_argument = key_value_head_count.get();
        let mut scale_argument = scale;
        let mut output_pointer = output.device_pointer;

        self.launch(
            CudaKernel::AttendHeads,
            LaunchShape {
                block_count_x: token_count.get(),
                block_count_y: query_head_count.get(),
                threads_per_block: head_dimension.get(),
            },
            &mut [
                (&raw mut queries_pointer).cast(),
                (&raw mut key_slots_pointer).cast(),
                (&raw mut value_slots_pointer).cast(),
                (&raw mut page_table_pointer).cast(),
                (&raw mut page_table_entry_count_argument).cast(),
                (&raw mut token_page_table_offsets_pointer).cast(),
                (&raw mut token_positions_pointer).cast(),
                (&raw mut tokens_per_page_argument).cast(),
                (&raw mut slot_count_argument).cast(),
                (&raw mut key_value_head_count_argument).cast(),
                (&raw mut scale_argument).cast(),
                (&raw mut output_pointer).cast(),
            ],
        )
    }

    fn launch_causal_convolve_channels(
        &self,
        CausalConvolveChannels {
            inputs,
            channel_kernels,
            token_count,
            sequences:
                StateSlotSequences {
                    token_starts,
                    token_counts,
                    state_slots,
                    sequence_count,
                },
            states:
                ConvolutionStates {
                    states,
                    state_slot_count,
                    channel_count,
                    kernel_size,
                },
            outputs,
        }: CausalConvolveChannels<'_>,
    ) -> Result<(), CudaKernelsError> {
        let [
            token_count,
            state_slot_count,
            channel_count,
            kernel_size,
            sequence_count,
        ] = [
            token_count.get(),
            state_slot_count.get(),
            channel_count.get(),
            kernel_size.get(),
            sequence_count.get(),
        ];
        let threads_per_block = channel_count.min(MAX_THREADS_PER_BLOCK);
        let channel_block_count = channel_count.div_ceil(threads_per_block);
        let mut pointers = [
            inputs.device_pointer,
            channel_kernels.device_pointer,
            token_starts.device_pointer,
            token_counts.device_pointer,
            state_slots.device_pointer,
        ];
        let mut counts = [token_count, state_slot_count, channel_count, kernel_size];
        let mut output_pointers = [states.device_pointer, outputs.device_pointer];
        let [
            inputs_pointer,
            channel_kernels_pointer,
            token_starts_pointer,
            token_counts_pointer,
            state_slots_pointer,
        ] = &mut pointers;
        let [
            token_count_argument,
            state_slot_count_argument,
            channel_count_argument,
            kernel_size_argument,
        ] = &mut counts;
        let [states_pointer, outputs_pointer] = &mut output_pointers;

        self.launch(
            CudaKernel::CausalConvolveChannels,
            LaunchShape {
                block_count_x: sequence_count,
                block_count_y: channel_block_count,
                threads_per_block,
            },
            &mut [
                ptr::from_mut(inputs_pointer).cast(),
                ptr::from_mut(channel_kernels_pointer).cast(),
                ptr::from_mut(token_starts_pointer).cast(),
                ptr::from_mut(token_counts_pointer).cast(),
                ptr::from_mut(state_slots_pointer).cast(),
                ptr::from_mut(token_count_argument).cast(),
                ptr::from_mut(state_slot_count_argument).cast(),
                ptr::from_mut(channel_count_argument).cast(),
                ptr::from_mut(kernel_size_argument).cast(),
                ptr::from_mut(states_pointer).cast(),
                ptr::from_mut(outputs_pointer).cast(),
            ],
        )
    }

    fn launch_gated_delta_rule_heads(
        &self,
        GatedDeltaRuleHeads {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values,
                    decay_inputs,
                    beta_inputs,
                    token_count,
                },
            gate_parameters: DeltaRuleGateParameters { a_logs, dt_biases },
            sequences:
                StateSlotSequences {
                    token_starts,
                    token_counts,
                    state_slots,
                    sequence_count,
                },
            states:
                DeltaRuleStates {
                    states,
                    state_slot_count,
                    value_head_count,
                    query_key_head_count,
                    key_dimension,
                    value_dimension,
                },
            outputs,
        }: GatedDeltaRuleHeads<'_>,
    ) -> Result<(), CudaKernelsError> {
        let mut pointers = [
            queries.device_pointer,
            keys.device_pointer,
            values.device_pointer,
            decay_inputs.device_pointer,
            beta_inputs.device_pointer,
            a_logs.device_pointer,
            dt_biases.device_pointer,
            token_starts.device_pointer,
            token_counts.device_pointer,
            state_slots.device_pointer,
        ];
        let mut counts = [
            token_count.get(),
            state_slot_count.get(),
            query_key_head_count.get(),
            key_dimension.get(),
        ];
        let mut output_pointers = [states.device_pointer, outputs.device_pointer];
        let [
            queries_pointer,
            keys_pointer,
            values_pointer,
            decay_inputs_pointer,
            beta_inputs_pointer,
            a_logs_pointer,
            dt_biases_pointer,
            token_starts_pointer,
            token_counts_pointer,
            state_slots_pointer,
        ] = &mut pointers;
        let [
            token_count_argument,
            state_slot_count_argument,
            query_key_head_count_argument,
            key_dimension_argument,
        ] = &mut counts;
        let [states_pointer, outputs_pointer] = &mut output_pointers;

        self.launch(
            CudaKernel::GatedDeltaRuleHeads,
            LaunchShape {
                block_count_x: sequence_count.get(),
                block_count_y: value_head_count.get(),
                threads_per_block: value_dimension.get(),
            },
            &mut [
                ptr::from_mut(queries_pointer).cast(),
                ptr::from_mut(keys_pointer).cast(),
                ptr::from_mut(values_pointer).cast(),
                ptr::from_mut(decay_inputs_pointer).cast(),
                ptr::from_mut(beta_inputs_pointer).cast(),
                ptr::from_mut(a_logs_pointer).cast(),
                ptr::from_mut(dt_biases_pointer).cast(),
                ptr::from_mut(token_starts_pointer).cast(),
                ptr::from_mut(token_counts_pointer).cast(),
                ptr::from_mut(state_slots_pointer).cast(),
                ptr::from_mut(token_count_argument).cast(),
                ptr::from_mut(state_slot_count_argument).cast(),
                ptr::from_mut(query_key_head_count_argument).cast(),
                ptr::from_mut(key_dimension_argument).cast(),
                ptr::from_mut(states_pointer).cast(),
                ptr::from_mut(outputs_pointer).cast(),
            ],
        )
    }

    fn load_kernel(kernel: CudaKernel) -> Result<LoadedKernel, CudaKernelsError> {
        let mut module: *mut c_void = ptr::null_mut();
        let load_status = CudaStatus {
            code: unsafe { cu_module_load_data(&raw mut module, kernel.cubin().as_ptr().cast()) },
        };

        load_status
            .is_success()
            .then_some(())
            .ok_or(CudaKernelsError::KernelModuleNotLoaded {
                kernel,
                status: load_status,
            })
            .and_then(|()| {
                let mut function: *mut c_void = ptr::null_mut();
                let function_status = CudaStatus {
                    code: unsafe {
                        cu_module_get_function(
                            &raw mut function,
                            module,
                            kernel.function_name().as_ptr(),
                        )
                    },
                };

                function_status
                    .is_success()
                    .then_some(LoadedKernel {
                        kernel,
                        module,
                        function,
                    })
                    .ok_or(CudaKernelsError::KernelFunctionNotFound {
                        kernel,
                        status: function_status,
                    })
            })
    }

    fn project_rows(
        &self,
        ProjectionKernel {
            kernel,
            weight_element_bytes,
            output_element_bytes,
            input_rows_argument,
            weight_argument,
            output_rows_argument,
        }: ProjectionKernel,
        LinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        }: LinearRows<'_>,
    ) -> Result<(), CudaKernelsError> {
        let [row_count, input_column_count, output_column_count] = [
            row_count.get(),
            input_column_count.get(),
            output_column_count.get(),
        ];

        Self::projection_launch_shape(kernel, row_count, output_column_count)
            .and_then(|launch_shape| {
                Self::ensure_buffers_hold(&[
                    BufferRequirement {
                        argument: input_rows_argument,
                        allocation: input_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, input_column_count],
                            size_of::<u16>(),
                        ),
                    },
                    BufferRequirement {
                        argument: weight_argument,
                        allocation: weight,
                        required_byte_count: checked_region_byte_count(
                            &[output_column_count, input_column_count],
                            weight_element_bytes,
                        ),
                    },
                    BufferRequirement {
                        argument: output_rows_argument,
                        allocation: output_rows,
                        required_byte_count: checked_region_byte_count(
                            &[row_count, output_column_count],
                            output_element_bytes,
                        ),
                    },
                ])
                .map(|()| launch_shape)
            })
            .and_then(|launch_shape| {
                let mut input_rows_pointer = input_rows.device_pointer;
                let mut weight_pointer = weight.device_pointer;
                let mut input_column_count_argument = input_column_count;
                let mut output_column_count_argument = output_column_count;
                let mut output_rows_pointer = output_rows.device_pointer;

                self.launch(
                    kernel,
                    launch_shape,
                    &mut [
                        (&raw mut input_rows_pointer).cast(),
                        (&raw mut weight_pointer).cast(),
                        (&raw mut input_column_count_argument).cast(),
                        (&raw mut output_column_count_argument).cast(),
                        (&raw mut output_rows_pointer).cast(),
                    ],
                )
            })
    }

    fn projection_launch_shape(
        kernel: CudaKernel,
        row_count: c_uint,
        output_column_count: c_uint,
    ) -> Result<LaunchShape, CudaKernelsError> {
        let output_columns_per_block =
            output_column_count.min(MAX_THREADS_PER_BLOCK / THREADS_PER_WARP);
        let output_column_block_count = output_column_count.div_ceil(output_columns_per_block);

        (output_column_block_count <= MAX_GRID_BLOCK_COUNT_Y)
            .then_some(LaunchShape {
                block_count_x: row_count,
                block_count_y: output_column_block_count,
                threads_per_block: output_columns_per_block.saturating_mul(THREADS_PER_WARP),
            })
            .ok_or(
                CudaKernelsError::ProjectionOutputColumnBlocksPastGridLimit {
                    kernel,
                    output_column_block_count,
                    max_grid_block_count_y: MAX_GRID_BLOCK_COUNT_Y,
                },
            )
    }

    fn unload_kernel(
        &LoadedKernel { kernel, module, .. }: &LoadedKernel,
    ) -> Result<(), CudaKernelsError> {
        let status = CudaStatus {
            code: unsafe { cu_module_unload(module) },
        };

        status
            .is_success()
            .then_some(())
            .ok_or(CudaKernelsError::KernelModuleNotUnloaded { kernel, status })
    }

    const fn whole_warp_threads(column_count: c_uint) -> c_uint {
        let threads = if column_count < MAX_THREADS_PER_BLOCK {
            column_count
        } else {
            MAX_THREADS_PER_BLOCK
        };

        threads.next_multiple_of(THREADS_PER_WARP)
    }
}
