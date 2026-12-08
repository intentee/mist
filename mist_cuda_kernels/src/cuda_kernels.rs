use std::ffi::c_char;
use std::ffi::c_int;
use std::ffi::c_uint;
use std::ffi::c_void;
use std::num::NonZeroU32;
use std::ptr;

use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_driver_api::cuda_version::CudaVersion;

use crate::accumulate_gptq_block_errors_into_pending_updates::AccumulateGptqBlockErrorsIntoPendingUpdates;
use crate::accumulate_running_absolute_maximum_of_rows::AccumulateRunningAbsoluteMaximumOfRows;
use crate::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use crate::add_rms_norm_and_quantize_rows::AddRmsNormAndQuantizeRows;
use crate::add_rms_norm_rows::AddRmsNormRows;
use crate::affine_rows::AffineRows;
use crate::attend_heads::AttendHeads;
use crate::attention_key_splits::AttentionKeySplits;
use crate::calibration_kernel_launch::CalibrationKernelLaunch;
use crate::causal_convolve_channels::CausalConvolveChannels;
use crate::cholesky_block::CholeskyBlock;
use crate::combine_expert_outputs::CombineExpertOutputs;
use crate::constants::DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL;
use crate::constants::MAX_DYNAMIC_SHARED_SIZE_BYTES_ATTRIBUTE_ID;
use crate::convolution_states::ConvolutionStates;
use crate::convolve_channels_and_derive_token_gates::ConvolveChannelsAndDeriveTokenGates;
use crate::cu_launch_config::CuLaunchConfig;
use crate::cuda_kernel::CudaKernel;
use crate::cuda_kernels_error::CudaKernelsError;
use crate::cuda_tensor_map::CudaTensorMap;
use crate::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;
use crate::delta_rule_decay_parameters::DeltaRuleDecayParameters;
use crate::delta_rule_head_normalization::DeltaRuleHeadNormalization;
use crate::delta_rule_states::DeltaRuleStates;
use crate::delta_rule_token_gate_inputs::DeltaRuleTokenGateInputs;
use crate::delta_rule_token_inputs::DeltaRuleTokenInputs;
use crate::dependent_launch::DependentLaunch;
use crate::derive_delta_rule_inputs::DeriveDeltaRuleInputs;
use crate::derive_delta_rule_token_gates::DeriveDeltaRuleTokenGates;
use crate::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use crate::expert_routing::ExpertRouting;
use crate::expert_tiles::ExpertTiles;
use crate::factor_cholesky_diagonal_block::FactorCholeskyDiagonalBlock;
use crate::fp8_e4m3_linear_rows::Fp8E4m3LinearRows;
use crate::fp8_e4m3_split_output_linear_rows::Fp8E4m3SplitOutputLinearRows;
use crate::fp8_e4m3_token_rows::Fp8E4m3TokenRows;
use crate::fp8_e4m3_weight::Fp8E4m3Weight;
use crate::gated_delta_rule_heads::GatedDeltaRuleHeads;
use crate::gated_rms_norm_rows::GatedRmsNormRows;
use crate::gather_embedding_rows::GatherEmbeddingRows;
use crate::gptq_kernel_launch::GptqKernelLaunch;
use crate::group_expert_assignments::GroupExpertAssignments;
use crate::highest_vocabulary_logit_rows::HighestVocabularyLogitRows;
use crate::kernel_dynamic_shared_memory::KernelDynamicSharedMemory;
use crate::kernel_launch::KernelLaunch;
use crate::kv_cells::KvCells;
use crate::launch_shape::LaunchShape;
use crate::layer_norm_rows::LayerNormRows;
use crate::linear_rows::LinearRows;
use crate::loaded_kernel::LoadedKernel;
use crate::low_rank_updated_linear_rows::LowRankUpdatedLinearRows;
use crate::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use crate::normalize_delta_rule_heads_and_derive_chunk_coefficients::NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients;
use crate::normalized_rows_quantization::NormalizedRowsQuantization;
use crate::nvfp4_expert_input_rows::Nvfp4ExpertInputRows;
use crate::nvfp4_expert_linear_rows::Nvfp4ExpertLinearRows;
use crate::nvfp4_expert_weights::Nvfp4ExpertWeights;
use crate::nvfp4_linear_rows::Nvfp4LinearRows;
use crate::nvfp4_linear_tensor_maps::Nvfp4LinearTensorMaps;
use crate::nvfp4_quantized_rows::Nvfp4QuantizedRows;
use crate::nvfp4_weight::Nvfp4Weight;
use crate::paired_bf16_projection::PairedBf16Projection;
use crate::paired_fp8_e4m3_and_bf16_projections::PairedFp8E4m3AndBf16Projections;
use crate::paired_projection_tensor_maps::PairedProjectionTensorMaps;
use crate::planned_kernel_launch::PlannedKernelLaunch;
use crate::programmatic_stream_serialization_attribute::ProgrammaticStreamSerializationAttribute;
use crate::quantize_fp8_e4m3_token_rows::QuantizeFp8E4m3TokenRows;
use crate::quantize_nvfp4_token_rows::QuantizeNvfp4TokenRows;
use crate::recurrent_state_fragments::RecurrentStateFragments;
use crate::rms_norm_rows::RmsNormRows;
use crate::row_grid_operand_tensor_maps::RowGridOperandTensorMaps;
use crate::swiglu_and_quantize_nvfp4_grouped_rows::SwigluAndQuantizeNvfp4GroupedRows;

use crate::round_doubles_to_floats::RoundDoublesToFloats;
use crate::route_tokens::RouteTokens;
use crate::scatter_rows::ScatterRows;
use crate::segment_chunks::SegmentChunks;
use crate::sigmoid_gate_elements::SigmoidGateElements;
use crate::slotted_sequences::SlottedSequences;
use crate::split_output_linear_rows::SplitOutputLinearRows;
use crate::sweep_gptq_column_block::SweepGptqColumnBlock;
use crate::swiglu_and_quantize_nvfp4_rows::SwigluAndQuantizeNvfp4Rows;
use crate::swiglu_rows::SwigluRows;
use crate::token_key_ranges::TokenKeyRanges;
use crate::token_row_columns::TokenRowColumns;
use crate::write_kv_cells::WriteKvCells;

#[link(name = "cuda")]
unsafe extern "C" {
    #[link_name = "cuCtxSynchronize"]
    fn cu_ctx_synchronize() -> c_uint;
    #[link_name = "cuFuncSetAttribute"]
    fn cu_func_set_attribute(function: *mut c_void, attribute: c_int, value: c_int) -> c_uint;
    #[link_name = "cuLaunchKernelEx"]
    fn cu_launch_kernel_ex(
        config: *const CuLaunchConfig,
        function: *mut c_void,
        kernel_parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> c_uint;
    #[link_name = "cuModuleGetFunction"]
    fn cu_module_get_function(
        function: *mut *mut c_void,
        module: *mut c_void,
        name: *const c_char,
    ) -> c_uint;
    #[link_name = "cuModuleGetGlobal_v2"]
    fn cu_module_get_global(
        device_pointer: *mut u64,
        byte_count: *mut usize,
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
    resident_thread_capacity: NonZeroU32,
}

impl CudaKernels {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current, of a resident thread capacity the device does not report, of a module the driver does not load or of a kernel function missing from it.
    pub fn load(device: CudaDevice) -> Result<Self, CudaKernelsError> {
        device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                device
                    .resident_thread_capacity()
                    .map_err(CudaKernelsError::ResidentThreadCapacityNotQueried)
            })
            .and_then(|resident_thread_capacity| {
                CudaKernel::all()
                    .into_iter()
                    .map(|kernel| Self::load_kernel(&device, kernel))
                    .collect::<Result<Vec<LoadedKernel>, CudaKernelsError>>()
                    .map(|loaded_kernels| Self {
                        device,
                        loaded_kernels,
                        resident_thread_capacity,
                    })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of an empty block, of a block outside the columns, of a buffer too small for its Cholesky factor, its unswept-weights-and-swept-errors buffer or its pending updates, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn accumulate_gptq_block_errors_into_pending_updates(
        &self,
        accumulate_gptq_block_errors_into_pending_updates: AccumulateGptqBlockErrorsIntoPendingUpdates,
    ) -> Result<(), CudaKernelsError> {
        self.validated_gptq_launch(
            GptqKernelLaunch::AccumulateGptqBlockErrorsIntoPendingUpdates(
                accumulate_gptq_block_errors_into_pending_updates,
            ),
        )
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows or running maximum, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn accumulate_running_absolute_maximum_of_rows(
        &self,
        accumulate_running_absolute_maximum_of_rows: AccumulateRunningAbsoluteMaximumOfRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Calibration(
            CalibrationKernelLaunch::AccumulateRunningAbsoluteMaximum(
                accumulate_running_absolute_maximum_of_rows,
            ),
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of columns that are not whole tiles, of a buffer too small for its rows or Gram matrix, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn accumulate_upper_triangle_of_column_gram(
        &self,
        accumulate_upper_triangle_of_column_gram: AccumulateUpperTriangleOfColumnGram,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Calibration(
            CalibrationKernelLaunch::AccumulateGram(accumulate_upper_triangle_of_column_gram),
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, scale or quantized rows, of NVFP4 rows that are not whole blocks, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn add_rms_norm_and_quantize_rows(
        &self,
        add_rms_norm_and_quantize_rows: AddRmsNormAndQuantizeRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::AddRmsNormAndQuantizeRows(
            add_rms_norm_and_quantize_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows or scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn add_rms_norm_rows(
        &self,
        add_rms_norm_rows: AddRmsNormRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::AddRmsNormRows(add_rms_norm_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a head shape the launch cannot take, of query heads that do not divide among the key-value heads, of a buffer too small for its tokens, slots or page table, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a page table entry or slot past its buffer.
    pub fn attend_heads(&self, attend_heads: &AttendHeads) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::AttendHeads(*attend_heads))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current or of a queued kernel that did not complete.
    pub fn await_queued_kernels(&self) -> Result<(), CudaKernelsError> {
        self.device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                let status = CudaStatus {
                    code: unsafe { cu_ctx_synchronize() },
                };

                status
                    .is_success()
                    .then_some(())
                    .ok_or(CudaKernelsError::QueuedKernelsNotCompleted { status })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its weights, rows or gates, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn combine_expert_outputs(
        &self,
        combine_expert_outputs: CombineExpertOutputs,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::CombineExpertOutputs(combine_expert_outputs))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of channel blocks past the grid limit, of tokens and heads past `u32`, of a buffer too small for its inputs, channel kernels, sequences, states, outputs or gates, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn convolve_channels_and_derive_token_gates(
        &self,
        convolve_channels_and_derive_token_gates: &ConvolveChannelsAndDeriveTokenGates,
    ) -> Result<(), CudaKernelsError> {
        let fixed_shape = convolve_channels_and_derive_token_gates.fixed_launch_shape();
        let planned = convolve_channels_and_derive_token_gates.planned_launch(fixed_shape);

        convolve_channels_and_derive_token_gates
            .validate(fixed_shape)
            .and_then(|()| {
                self.launch_convolve_channels_and_derive_token_gates(
                    convolve_channels_and_derive_token_gates,
                    planned,
                )
            })
            .and_then(|()| self.await_kernel(planned.kernel))
    }

    #[must_use]
    pub const fn cuda_toolkit_version() -> CudaVersion {
        include!(concat!(env!("OUT_DIR"), "/kernels_cuda_toolkit_version.rs"))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of chunk coefficients that do not read the convolution's outputs, sequences and gates, of query and key channels that do not lead the convolved channels, of blocks past the grid limit, of any invalid argument of the convolution, the gate derivation or the chunk coefficients, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a sequence of other than one new token.
    pub fn derive_delta_rule_inputs_of_one_new_token_per_sequence(
        &self,
        arguments: &DeriveDeltaRuleInputs,
    ) -> Result<(), CudaKernelsError> {
        let fixed_shape = arguments.fixed_launch_shape();
        let planned = arguments.planned_launch(fixed_shape);

        arguments
            .validate(fixed_shape)
            .and_then(|()| {
                self.launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
                    arguments, planned,
                )
            })
            .and_then(|()| self.await_kernel(planned.kernel))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of rotated pairs past the block limit, of a buffer too small for its positions, frequencies, cosines or sines, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn derive_rotary_cosines_and_sines(
        &self,
        derive_rotary_cosines_and_sines: DeriveRotaryCosinesAndSines,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::DeriveRotaryCosinesAndSines(
            derive_rotary_cosines_and_sines,
        ))
    }

    #[must_use]
    pub const fn device(&self) -> &CudaDevice {
        &self.device
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its F32 rows, weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_affine_rows(&self, f32_affine_rows: AffineRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::F32AffineRows(f32_affine_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its F32 rows, F32 weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_layer_norm_rows(
        &self,
        f32_layer_norm_rows: LayerNormRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::F32LayerNormRows(f32_layer_norm_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, F32 weight or F32 logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn f32_weight_logit_rows(
        &self,
        f32_weight_logit_rows: LinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::F32WeightLogitRows(f32_weight_logit_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a block outside the matrix, of a buffer too small for its matrix or failed pivot row, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn factor_cholesky_diagonal_block(
        &self,
        factor_cholesky_diagonal_block: FactorCholeskyDiagonalBlock,
    ) -> Result<(), CudaKernelsError> {
        self.validated_gptq_launch(GptqKernelLaunch::FactorCholeskyDiagonalBlock(
            factor_cholesky_diagonal_block,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of a buffer too small for its code rows, token scales, weight code rows, output channel scales or output rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn fp8_e4m3_linear_rows(
        &self,
        fp8_e4m3_linear_rows: Fp8E4m3LinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Fp8E4m3LinearRows(fp8_e4m3_linear_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its code rows, scales, weight or output segments, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn fp8_e4m3_split_output_linear_rows(
        &self,
        fp8_e4m3_split_output_linear_rows: Fp8E4m3SplitOutputLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Fp8E4m3SplitOutputLinearRows(
            fp8_e4m3_split_output_linear_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a head shape the launch cannot take, of value heads that do not divide among the query-key heads, of a buffer too small for its tokens, heads, sequences or states, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a sequence's tokens or recurrent state fragments past their buffers.
    pub fn gated_delta_rule_heads(
        &self,
        gated_delta_rule_heads: &GatedDeltaRuleHeads,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::GatedDeltaRuleHeads(*gated_delta_rule_heads))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, gates or scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn gated_rms_norm_rows(
        &self,
        gated_rms_norm_rows: GatedRmsNormRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::GatedRmsNormRows(gated_rms_norm_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows or token ids, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a token id past the embedding rows.
    pub fn gather_embedding_rows(
        &self,
        gather_embedding_rows: GatherEmbeddingRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::GatherEmbeddingRows(gather_embedding_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its F32 rows or token ids, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a token id past the embedding rows.
    pub fn gather_f32_embedding_rows(
        &self,
        gather_f32_embedding_rows: GatherEmbeddingRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::GatherF32EmbeddingRows(
            gather_f32_embedding_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of routing past the kernels' limits, of a buffer too small for its assignments or expert tiles, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn group_expert_assignments(
        &self,
        group_expert_assignments: GroupExpertAssignments,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::GroupExpertAssignments(
            group_expert_assignments,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its logit rows, vocabulary token bits or highest logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn highest_vocabulary_logit_rows(
        &self,
        highest_vocabulary_logit_rows: HighestVocabularyLogitRows,
    ) -> Result<(), CudaKernelsError> {
        let planned = highest_vocabulary_logit_rows
            .fixed_launch_shape(self.resident_thread_capacity)
            .planned_launch(
                CudaKernel::HighestVocabularyLogitRows,
                highest_vocabulary_logit_rows.row_count.get(),
            );

        highest_vocabulary_logit_rows.validate().and_then(|()| {
            self.launch_highest_vocabulary_logit_rows(highest_vocabulary_logit_rows, planned)
                .and_then(|()| self.await_kernel(planned.kernel))
        })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, F32 weight, F32 bias or F32 output, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn layer_norm_rows(&self, layer_norm_rows: LayerNormRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::LayerNormRows(layer_norm_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows or weight, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn linear_rows(&self, linear_rows: LinearRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::LinearRows(linear_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns that need more blocks than the grid allows, of a buffer too small for its rows, weight or F32 logits, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn logit_rows(&self, logit_rows: LinearRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::LogitRows(logit_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of a buffer too small for its rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn low_rank_updated_linear_rows(
        &self,
        low_rank_updated_linear_rows: LowRankUpdatedLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::LowRankUpdatedLinearRows(
            low_rank_updated_linear_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of head columns or rotated pairs past the launch limits, of rotated columns past a head, of head counts past u32, of a buffer too small for its heads, norm scales, positions or frequencies, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn normalize_and_rotate_attention_heads(
        &self,
        normalize_and_rotate_attention_heads: NormalizeAndRotateAttentionHeads,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::NormalizeAndRotateAttentionHeads(
            normalize_and_rotate_attention_heads,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a head shape the launch cannot take, of value heads that do not divide among the query-key heads, of a buffer too small for its tokens, heads, sequences, chunk coefficients or states, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a sequence's tokens past their buffers or a sequence of more chunks than the launch holds.
    pub fn normalize_delta_rule_heads_and_derive_chunk_coefficients(
        &self,
        normalize_delta_rule_heads_and_derive_chunk_coefficients: &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
    ) -> Result<(), CudaKernelsError> {
        let planned = normalize_delta_rule_heads_and_derive_chunk_coefficients.planned_launch(
            normalize_delta_rule_heads_and_derive_chunk_coefficients.fixed_launch_shape(),
        );

        normalize_delta_rule_heads_and_derive_chunk_coefficients
            .validate()
            .and_then(|()| {
                self.launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
                    normalize_delta_rule_heads_and_derive_chunk_coefficients,
                    planned,
                )
            })
            .and_then(|()| self.await_kernel(planned.kernel))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of routing past the kernels' limits, of input columns that are not whole k groups, of accumulator scales shared by partial tiles, of output columns past the grid limit, of operands that are not 16-byte aligned, of a buffer too small for its rows, expert weights or tiles, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn nvfp4_expert_linear_rows(
        &self,
        nvfp4_expert_linear_rows: Nvfp4ExpertLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Nvfp4ExpertLinearRows(
            nvfp4_expert_linear_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of input columns that are not whole NVFP4 blocks, of output columns past the grid limit, of a buffer too small for its rows, packed weight rows, block scales or global scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn nvfp4_linear_rows(
        &self,
        nvfp4_linear_rows: Nvfp4LinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Nvfp4LinearRows(nvfp4_linear_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of output columns past the grid limit, of unaligned operands, of a buffer too small for its code rows, scales, weights, output segments or BF16 output rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn paired_fp8_e4m3_and_bf16_projections(
        &self,
        paired_fp8_e4m3_and_bf16_projections: PairedFp8E4m3AndBf16Projections,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::PairedFp8E4m3AndBf16Projections(
            paired_fp8_e4m3_and_bf16_projections,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its input rows, code rows or token scales, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn quantize_fp8_e4m3_token_rows(
        &self,
        quantize_fp8_e4m3_token_rows: QuantizeFp8E4m3TokenRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::QuantizeFp8E4m3TokenRows(
            quantize_fp8_e4m3_token_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of columns that are not whole NVFP4 blocks, of rows that are not 16-byte aligned, of a buffer too small for its operands, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn quantize_nvfp4_token_rows(
        &self,
        quantize_nvfp4_token_rows: QuantizeNvfp4TokenRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::QuantizeNvfp4TokenRows(
            quantize_nvfp4_token_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows or weight, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn rms_norm_rows(&self, rms_norm_rows: RmsNormRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::RmsNormRows(rms_norm_rows))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its doubles or floats, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn round_doubles_to_floats(
        &self,
        round_doubles_to_floats: RoundDoublesToFloats,
    ) -> Result<(), CudaKernelsError> {
        self.validated_gptq_launch(GptqKernelLaunch::RoundDoublesToFloats(
            round_doubles_to_floats,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of routing past the kernels' limits, of a buffer too small for its logits, experts or weights, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn route_tokens(&self, route_tokens: RouteTokens) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::RouteTokens(route_tokens))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, row indices or destination rows, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a row index past the destination rows.
    pub fn scatter_rows(&self, scatter_rows: ScatterRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::Calibration(
            CalibrationKernelLaunch::Scatter(scatter_rows),
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its elements, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn sigmoid_gate_elements(
        &self,
        sigmoid_gate_elements: SigmoidGateElements,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::SigmoidGateElements(sigmoid_gate_elements))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a block outside the matrix or without trailing columns, of a buffer too small for its matrix, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn solve_cholesky_panel(&self, block: CholeskyBlock) -> Result<(), CudaKernelsError> {
        self.validated_gptq_launch(GptqKernelLaunch::SolveCholeskyPanel(block))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its rows, weight or output segments, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn split_output_linear_rows(
        &self,
        split_output_linear_rows: SplitOutputLinearRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::SplitOutputLinearRows(
            split_output_linear_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of an empty block, of a block outside the columns, of scales that do not cover the columns, of a buffer too small for its operands, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn sweep_gptq_column_block(
        &self,
        sweep_gptq_column_block: SweepGptqColumnBlock,
    ) -> Result<(), CudaKernelsError> {
        self.validated_gptq_launch(GptqKernelLaunch::SweepGptqColumnBlock(
            sweep_gptq_column_block,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of routing past the kernels' limits, of columns that are not whole NVFP4 blocks, of gate, up or code rows that are not vector aligned, of a buffer too small for its operands, expert input global scales or tiles, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn swiglu_and_quantize_nvfp4_grouped_rows(
        &self,
        swiglu_and_quantize_nvfp4_grouped_rows: SwigluAndQuantizeNvfp4GroupedRows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::SwigluAndQuantizeNvfp4GroupedRows(
            swiglu_and_quantize_nvfp4_grouped_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of columns that are not whole NVFP4 blocks, of rows or codes that are not vector aligned, of a buffer too small for its operands or input global scale, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn swiglu_and_quantize_nvfp4_rows(
        &self,
        swiglu_and_quantize_nvfp4_rows: SwigluAndQuantizeNvfp4Rows,
    ) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::SwigluAndQuantizeNvfp4Rows(
            swiglu_and_quantize_nvfp4_rows,
        ))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its elements, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn swiglu_rows(&self, swiglu_rows: SwigluRows) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::SwigluRows(swiglu_rows))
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
    /// Returns the [`CudaKernelsError`] of a block outside the matrix or without trailing columns, of a buffer too small for its matrix, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub fn update_cholesky_trailing_rows(
        &self,
        block: CholeskyBlock,
    ) -> Result<(), CudaKernelsError> {
        self.validated_gptq_launch(GptqKernelLaunch::UpdateCholeskyTrailingRows(block))
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a buffer too small for its tokens or slots, of a buffer whose required byte count overflows, of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete, which includes a token slot past the slots.
    pub fn write_kv_cells(&self, write_kv_cells: WriteKvCells) -> Result<(), CudaKernelsError> {
        self.validated_launch(&KernelLaunch::WriteKvCells(write_kv_cells))
    }

    pub(crate) fn await_kernel(&self, kernel: CudaKernel) -> Result<(), CudaKernelsError> {
        self.device
            .make_current()
            .map_err(CudaKernelsError::ContextNotMadeCurrent)
            .and_then(|()| {
                let status = CudaStatus {
                    code: unsafe { cu_ctx_synchronize() },
                };

                status
                    .is_success()
                    .then_some(())
                    .ok_or(CudaKernelsError::KernelNotCompleted { kernel, status })
            })
    }

    pub(crate) fn launch_accumulate_gptq_block_errors_into_pending_updates(
        &self,
        AccumulateGptqBlockErrorsIntoPendingUpdates {
            hessian_upper_cholesky_factor,
            column_count,
            row_count,
            block_start,
            block_end,
            unswept_weights_and_swept_errors,
            pending_updates,
        }: AccumulateGptqBlockErrorsIntoPendingUpdates,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut hessian_upper_cholesky_factor_pointer =
            hessian_upper_cholesky_factor.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut row_count_argument = row_count.get();
        let mut block_start_argument = block_start.get();
        let mut block_end_argument = block_end.get();
        let mut unswept_weights_and_swept_errors_pointer =
            unswept_weights_and_swept_errors.device_pointer;
        let mut pending_updates_pointer = pending_updates.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut hessian_upper_cholesky_factor_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
                (&raw mut unswept_weights_and_swept_errors_pointer).cast(),
                (&raw mut pending_updates_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_accumulate_running_absolute_maximum_of_rows(
        &self,
        AccumulateRunningAbsoluteMaximumOfRows {
            rows,
            column_count,
            running_maximum,
            ..
        }: AccumulateRunningAbsoluteMaximumOfRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut rows_pointer = rows.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut running_maximum_pointer = running_maximum.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut rows_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut running_maximum_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_accumulate_upper_triangle_of_column_gram(
        &self,
        AccumulateUpperTriangleOfColumnGram {
            rows,
            row_count,
            column_count,
            gram,
        }: AccumulateUpperTriangleOfColumnGram,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut rows_pointer = rows.device_pointer;
        let mut row_count_argument = row_count.get();
        let mut column_count_argument = column_count.get();
        let mut gram_pointer = gram.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut rows_pointer).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut gram_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_add_rms_norm_and_quantize_rows(
        &self,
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
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut residual_rows_pointer = residual_rows.device_pointer;
        let mut branch_rows_pointer = branch_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut sum_rows_pointer = sum_rows.device_pointer;
        let mut normalized_rows_pointer = normalized_rows.device_pointer;
        let mut quantized_pointers = match quantization {
            NormalizedRowsQuantization::Fp8E4m3(Fp8E4m3TokenRows {
                code_rows,
                token_scales,
            }) => vec![code_rows.device_pointer, token_scales.device_pointer],
            NormalizedRowsQuantization::Nvfp4 {
                input_global_scale,
                quantized_rows:
                    Nvfp4QuantizedRows {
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

        self.launch(planned, &mut kernel_parameters)
    }

    pub(crate) fn launch_add_rms_norm_rows(
        &self,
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
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut residual_rows_pointer = residual_rows.device_pointer;
        let mut branch_rows_pointer = branch_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut sum_rows_pointer = sum_rows.device_pointer;
        let mut normalized_rows_pointer = normalized_rows.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch(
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

    pub(crate) fn launch_attend_heads(
        &self,
        &AttendHeads {
            queries,
            query_head_count,
            token_count,
            query_tiles,
            kv_cells:
                KvCells {
                    key_cells,
                    value_cells,
                    kv_page_count,
                    elements_per_kv_page,
                    tokens_per_page,
                    key_value_head_count,
                    head_dimension,
                    element,
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
            scale,
            key_splits:
                AttentionKeySplits {
                    partial_weighted_values,
                    partial_score_maxima,
                    partial_weight_sums,
                    fold_counters,
                    token_key_split_offsets,
                    key_split_thread_blocks_per_token,
                    ..
                },
            output,
            ..
        }: &AttendHeads,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut queries_pointer = queries.device_pointer;
        let mut key_cells_pointer = key_cells.device_pointer;
        let mut value_cells_pointer = value_cells.device_pointer;
        let mut page_table_pointer = page_table.device_pointer;
        let mut page_table_entry_count_argument = page_table_entry_count.get();
        let mut token_page_table_offsets_pointer = token_page_table_offsets.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut query_tiles_pointer = query_tiles.device_pointer;
        let mut token_count_argument = token_count.get();
        let mut tokens_per_page_argument = tokens_per_page.get();
        let mut kv_page_count_argument = kv_page_count.get();
        let mut elements_per_kv_page_argument = elements_per_kv_page.get();
        let mut query_head_count_argument = query_head_count.get();
        let mut key_value_head_count_argument = key_value_head_count.get();
        let mut head_column_count_argument = head_dimension.get();
        let mut scale_argument = scale;
        let mut partial_weighted_values_pointer = partial_weighted_values.device_pointer;
        let mut partial_score_maxima_pointer = partial_score_maxima.device_pointer;
        let mut partial_weight_sums_pointer = partial_weight_sums.device_pointer;
        let mut fold_counters_pointer = fold_counters.device_pointer;
        let mut token_key_split_offsets_pointer = token_key_split_offsets.device_pointer;
        let mut key_split_count_argument = key_split_thread_blocks_per_token.get();
        let mut output_pointer = output.device_pointer;
        let mut cache_scale_pointers = element.scale_device_pointers();
        let mut kernel_parameters: Vec<*mut c_void> = vec![
            (&raw mut queries_pointer).cast(),
            (&raw mut key_cells_pointer).cast(),
            (&raw mut value_cells_pointer).cast(),
        ];

        kernel_parameters.extend(
            cache_scale_pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast::<c_void>()),
        );
        kernel_parameters.extend([
            (&raw mut page_table_pointer).cast(),
            (&raw mut page_table_entry_count_argument).cast(),
            (&raw mut token_page_table_offsets_pointer).cast(),
            (&raw mut token_positions_pointer).cast(),
            (&raw mut query_tiles_pointer).cast(),
            (&raw mut token_count_argument).cast(),
            (&raw mut tokens_per_page_argument).cast(),
            (&raw mut kv_page_count_argument).cast(),
            (&raw mut elements_per_kv_page_argument).cast(),
            (&raw mut query_head_count_argument).cast(),
            (&raw mut key_value_head_count_argument).cast(),
            (&raw mut head_column_count_argument).cast(),
            (&raw mut scale_argument).cast(),
            (&raw mut partial_weighted_values_pointer).cast(),
            (&raw mut partial_score_maxima_pointer).cast(),
            (&raw mut partial_weight_sums_pointer).cast(),
            (&raw mut fold_counters_pointer).cast(),
            (&raw mut token_key_split_offsets_pointer).cast(),
            (&raw mut key_split_count_argument).cast(),
            (&raw mut output_pointer).cast(),
        ]);

        self.launch(planned, &mut kernel_parameters)
    }

    pub(crate) fn launch_calibration_kernel(
        &self,
        launch: CalibrationKernelLaunch,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        match launch {
            CalibrationKernelLaunch::AccumulateGram(arguments) => {
                self.launch_accumulate_upper_triangle_of_column_gram(arguments, planned)
            }
            CalibrationKernelLaunch::AccumulateRunningAbsoluteMaximum(arguments) => {
                self.launch_accumulate_running_absolute_maximum_of_rows(arguments, planned)
            }
            CalibrationKernelLaunch::Scatter(arguments) => {
                self.launch_scatter_rows(arguments, planned)
            }
        }
    }

    pub(crate) fn launch_combine_expert_outputs(
        &self,
        CombineExpertOutputs {
            token_expert_routing_weights,
            assignment_grouped_row_indices,
            expert_output_rows,
            experts_per_token,
            column_count,
            token_count,
            output_rows,
        }: CombineExpertOutputs,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut token_expert_routing_weights_pointer = token_expert_routing_weights.device_pointer;
        let mut assignment_grouped_row_indices_pointer =
            assignment_grouped_row_indices.device_pointer;
        let mut expert_output_rows_pointer = expert_output_rows.device_pointer;
        let mut experts_per_token_argument = experts_per_token.get();
        let mut column_count_argument = column_count.get();
        let mut token_count_argument = token_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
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

    pub(crate) fn launch_convolve_channels_and_derive_token_gates(
        &self,
        &ConvolveChannelsAndDeriveTokenGates {
            convolution:
                CausalConvolveChannels {
                    inputs,
                    channel_kernels,
                    token_count,
                    sequences:
                        SlottedSequences {
                            token_starts,
                            token_counts,
                            sequence_slots,
                            sequence_count,
                        },
                    token_chunks:
                        SegmentChunks {
                            chunks: token_chunks,
                            chunk_count: token_chunk_count,
                        },
                    states:
                        ConvolutionStates {
                            fragments:
                                RecurrentStateFragments {
                                    addresses,
                                    sequence_slot_count,
                                    fragments_per_sequence_slot,
                                    first_fragment,
                                },
                            channel_count,
                            kernel_size,
                        },
                    mid_segment_snapshot_saves,
                    outputs,
                },
            token_gates:
                token_gates @ DeriveDeltaRuleTokenGates {
                    gate_inputs:
                        DeltaRuleTokenGateInputs {
                            decay_inputs,
                            beta_inputs,
                        },
                    decay_parameters:
                        DeltaRuleDecayParameters {
                            decay_rates,
                            dt_biases,
                        },
                    value_head_count,
                    token_gates: token_gates_region,
                    ..
                },
        }: &ConvolveChannelsAndDeriveTokenGates,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut inputs_pointer = inputs.device_pointer;
        let mut channel_kernels_pointer = channel_kernels.device_pointer;
        let mut token_starts_pointer = token_starts.device_pointer;
        let mut token_counts_pointer = token_counts.device_pointer;
        let mut sequence_slots_pointer = sequence_slots.device_pointer;
        let mut sequence_count_argument = sequence_count.get();
        let mut token_chunks_pointer = token_chunks.device_pointer;
        let mut token_chunk_count_argument = token_chunk_count.get();
        let mut token_count_argument = token_count.get();
        let mut sequence_slot_count_argument = sequence_slot_count.get();
        let mut channel_count_argument = channel_count.get();
        let mut kernel_size_argument = kernel_size.get();
        let mut fragment_addresses_pointer = addresses.device_pointer;
        let mut fragments_per_sequence_slot_argument = fragments_per_sequence_slot.get();
        let mut first_fragment_argument = first_fragment;
        let mut mid_segment_snapshot_saves_argument = mid_segment_snapshot_saves.kernel_parameter();
        let mut outputs_pointer = outputs.device_pointer;
        let mut decay_inputs_pointer = decay_inputs.rows.device_pointer;
        let mut decay_input_token_row_column_count_argument = decay_inputs.row_column_count.get();
        let mut first_decay_input_column_argument = decay_inputs.first_column;
        let mut beta_inputs_pointer = beta_inputs.rows.device_pointer;
        let mut beta_input_token_row_column_count_argument = beta_inputs.row_column_count.get();
        let mut first_beta_input_column_argument = beta_inputs.first_column;
        let mut decay_rates_pointer = decay_rates.device_pointer;
        let mut dt_biases_pointer = dt_biases.device_pointer;
        let mut token_head_count_argument = token_gates.saturating_token_gate_count();
        let mut value_head_count_argument = value_head_count.get();
        let mut token_gates_pointer = token_gates_region.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut inputs_pointer).cast(),
                (&raw mut channel_kernels_pointer).cast(),
                (&raw mut token_starts_pointer).cast(),
                (&raw mut token_counts_pointer).cast(),
                (&raw mut sequence_slots_pointer).cast(),
                (&raw mut sequence_count_argument).cast(),
                (&raw mut token_chunks_pointer).cast(),
                (&raw mut token_chunk_count_argument).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut sequence_slot_count_argument).cast(),
                (&raw mut channel_count_argument).cast(),
                (&raw mut kernel_size_argument).cast(),
                (&raw mut fragment_addresses_pointer).cast(),
                (&raw mut fragments_per_sequence_slot_argument).cast(),
                (&raw mut first_fragment_argument).cast(),
                (&raw mut mid_segment_snapshot_saves_argument).cast(),
                (&raw mut outputs_pointer).cast(),
                (&raw mut decay_inputs_pointer).cast(),
                (&raw mut decay_input_token_row_column_count_argument).cast(),
                (&raw mut first_decay_input_column_argument).cast(),
                (&raw mut beta_inputs_pointer).cast(),
                (&raw mut beta_input_token_row_column_count_argument).cast(),
                (&raw mut first_beta_input_column_argument).cast(),
                (&raw mut decay_rates_pointer).cast(),
                (&raw mut dt_biases_pointer).cast(),
                (&raw mut token_head_count_argument).cast(),
                (&raw mut value_head_count_argument).cast(),
                (&raw mut token_gates_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_derive_delta_rule_inputs_of_one_new_token_per_sequence(
        &self,
        &DeriveDeltaRuleInputs {
            convolution_and_token_gates:
                ConvolveChannelsAndDeriveTokenGates {
                    convolution,
                    token_gates,
                },
            head_normalization_and_chunk_coefficients: chunk_coefficients,
        }: &DeriveDeltaRuleInputs,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let convolution_fragments = convolution.states.fragments;
        let delta_rule_fragments = chunk_coefficients.states.fragments;
        let gate_inputs = token_gates.gate_inputs;
        let mut pointers = [
            convolution.inputs.device_pointer,
            convolution.channel_kernels.device_pointer,
            convolution.sequences.token_starts.device_pointer,
            convolution.sequences.token_counts.device_pointer,
            convolution.sequences.sequence_slots.device_pointer,
            convolution_fragments.addresses.device_pointer,
            convolution.outputs.device_pointer,
            gate_inputs.decay_inputs.rows.device_pointer,
            gate_inputs.beta_inputs.rows.device_pointer,
            token_gates.decay_parameters.decay_rates.device_pointer,
            token_gates.decay_parameters.dt_biases.device_pointer,
            token_gates.token_gates.device_pointer,
            chunk_coefficients.query_columns.rows.device_pointer,
            chunk_coefficients.token_positions.device_pointer,
            delta_rule_fragments.addresses.device_pointer,
            delta_rule_fragments.addresses.device_pointer,
            chunk_coefficients.normalized_queries.device_pointer,
            chunk_coefficients.normalized_keys.device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .residual_weights
                .device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .query_coefficients
                .device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .decays_to_chunk_end
                .device_pointer,
            chunk_coefficients
                .chunk_coefficients
                .decays_since_chunk_start
                .device_pointer,
        ];
        let mut words = [
            convolution.sequences.sequence_count.get(),
            convolution.token_count.get(),
            convolution_fragments.sequence_slot_count.get(),
            convolution.states.channel_count.get(),
            convolution.states.kernel_size.get(),
            convolution_fragments.fragments_per_sequence_slot.get(),
            convolution_fragments.first_fragment,
            gate_inputs.decay_inputs.row_column_count.get(),
            gate_inputs.decay_inputs.first_column,
            gate_inputs.beta_inputs.row_column_count.get(),
            gate_inputs.beta_inputs.first_column,
            chunk_coefficients.query_columns.row_column_count.get(),
            chunk_coefficients.query_columns.first_column,
            chunk_coefficients.first_key_column,
            delta_rule_fragments.sequence_slot_count.get(),
            chunk_coefficients.states.query_key_head_count.get(),
            chunk_coefficients.states.value_head_count.get(),
            chunk_coefficients.states.key_dimension.get(),
            chunk_coefficients.states.value_dimension.get(),
            delta_rule_fragments.fragments_per_sequence_slot.get(),
            chunk_coefficients.states.first_open_chunk_rows_fragment,
            chunk_coefficients.states.first_open_chunk_keys_fragment,
        ];
        let mut normalization = [
            chunk_coefficients.normalization.epsilon,
            chunk_coefficients.normalization.query_scale,
        ];

        self.launch(
            planned,
            &mut pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast())
                .chain(words.iter_mut().map(|word| ptr::from_mut(word).cast()))
                .chain(
                    normalization
                        .iter_mut()
                        .map(|value| ptr::from_mut(value).cast()),
                )
                .collect::<Vec<*mut c_void>>(),
        )
    }

    pub(crate) fn launch_derive_rotary_cosines_and_sines(
        &self,
        DeriveRotaryCosinesAndSines {
            positions,
            inverse_frequencies,
            rotated_pair_count,
            rotary_cosines,
            rotary_sines,
            ..
        }: DeriveRotaryCosinesAndSines,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut positions_pointer = positions.device_pointer;
        let mut inverse_frequencies_pointer = inverse_frequencies.device_pointer;
        let mut rotated_pair_count = rotated_pair_count.get();
        let mut rotary_cosines_pointer = rotary_cosines.device_pointer;
        let mut rotary_sines_pointer = rotary_sines.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut positions_pointer).cast(),
                (&raw mut inverse_frequencies_pointer).cast(),
                (&raw mut rotated_pair_count).cast(),
                (&raw mut rotary_cosines_pointer).cast(),
                (&raw mut rotary_sines_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_f32_affine_rows(
        &self,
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
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut bias_pointer = bias.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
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

    pub(crate) fn launch_f32_layer_norm_rows(
        &self,
        f32_layer_norm_rows: LayerNormRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        self.launch_layer_norm(f32_layer_norm_rows, planned)
    }

    pub(crate) fn launch_f32_weight_logit_rows(
        &self,
        f32_weight_logit_rows: LinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        self.launch_projection(f32_weight_logit_rows, planned)
    }

    pub(crate) fn launch_factor_cholesky_diagonal_block(
        &self,
        FactorCholeskyDiagonalBlock {
            block,
            failed_pivot_row,
        }: FactorCholeskyDiagonalBlock,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let CholeskyBlock {
            matrix,
            column_count,
            block_start,
            block_end,
        } = block;
        let mut matrix_pointer = matrix.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut block_start_argument = block_start;
        let mut block_end_argument = block_end.get();
        let mut failed_pivot_row_pointer = failed_pivot_row.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut matrix_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
                (&raw mut failed_pivot_row_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_fp8_e4m3_linear_rows(
        &self,
        Fp8E4m3LinearRows {
            input_rows:
                Fp8E4m3TokenRows {
                    code_rows: input_code_rows,
                    token_scales,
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
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut token_scales_pointer = token_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        if planned.kernel == CudaKernel::Fp8E4m3LinearMmaRowGridTilesStagedByTma {
            let mut tensor_maps_argument = tensor_maps;

            self.launch(
                planned,
                &mut [
                    (&raw mut tensor_maps_argument).cast(),
                    (&raw mut token_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_rows_pointer).cast(),
                ],
            )
        } else {
            self.launch(
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut token_scales_pointer).cast(),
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

    pub(crate) fn launch_fp8_e4m3_split_output_linear_rows(
        &self,
        Fp8E4m3SplitOutputLinearRows {
            input_rows:
                Fp8E4m3TokenRows {
                    code_rows: input_code_rows,
                    token_scales,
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
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut token_scales_pointer = token_scales.device_pointer;
        let mut weight_code_rows_pointer = weight_code_rows.device_pointer;
        let mut output_channel_scales_pointer = output_channel_scales.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel == CudaKernel::Fp8E4m3SplitOutputLinearMmaRowGridTilesStagedByTma {
            let mut tensor_maps_argument = tensor_maps;

            self.launch(
                planned,
                &mut [
                    (&raw mut tensor_maps_argument).cast(),
                    (&raw mut token_scales_pointer).cast(),
                    (&raw mut output_channel_scales_pointer).cast(),
                    (&raw mut input_column_count_argument).cast(),
                    (&raw mut output_column_count_argument).cast(),
                    (&raw mut row_count_argument).cast(),
                    (&raw mut output_segments_argument).cast(),
                ],
            )
        } else {
            self.launch(
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut token_scales_pointer).cast(),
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

    pub(crate) fn launch_gated_delta_rule_heads(
        &self,
        &GatedDeltaRuleHeads {
            token_inputs:
                DeltaRuleTokenInputs {
                    queries,
                    keys,
                    values:
                        TokenRowColumns {
                            rows: values,
                            row_column_count: value_row_column_count,
                            first_column: first_value_column,
                        },
                    token_gates,
                    token_positions,
                    token_count,
                },
            chunk_coefficients:
                DeltaRuleChunkCoefficients {
                    residual_weights,
                    query_coefficients,
                    decays_to_chunk_end,
                    decays_since_chunk_start,
                },
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    ..
                },
            states:
                DeltaRuleStates {
                    fragments:
                        RecurrentStateFragments {
                            addresses,
                            sequence_slot_count,
                            fragments_per_sequence_slot,
                            first_fragment,
                        },
                    first_open_chunk_rows_fragment,
                    first_open_chunk_keys_fragment,
                    query_key_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            mid_segment_snapshot_saves,
            outputs,
        }: &GatedDeltaRuleHeads,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_pointers = [
            queries.device_pointer,
            keys.device_pointer,
            values.device_pointer,
        ];
        let mut value_columns = [value_row_column_count.get(), first_value_column];
        let mut coefficient_pointers = [
            token_gates.device_pointer,
            residual_weights.device_pointer,
            query_coefficients.device_pointer,
            decays_to_chunk_end.device_pointer,
            decays_since_chunk_start.device_pointer,
        ];
        let mut sequence_pointers = [
            token_positions.device_pointer,
            token_starts.device_pointer,
            token_counts.device_pointer,
            sequence_slots.device_pointer,
        ];
        let mut counts = [
            token_count.get(),
            sequence_slot_count.get(),
            query_key_head_count.get(),
            key_dimension.get(),
            value_dimension.get(),
        ];
        let mut fragment_addresses = [addresses.device_pointer, addresses.device_pointer];
        let mut fragment_counts = [
            fragments_per_sequence_slot.get(),
            first_fragment,
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
        ];
        let mut outputs_pointer = outputs.device_pointer;
        let [queries_pointer, keys_pointer, values_pointer] = &mut input_pointers;
        let [value_row_column_count_argument, first_value_column_argument] = &mut value_columns;
        let [
            token_gates_pointer,
            residual_weights_pointer,
            query_coefficients_pointer,
            decays_to_chunk_end_pointer,
            decays_since_chunk_start_pointer,
        ] = &mut coefficient_pointers;
        let [
            token_positions_pointer,
            token_starts_pointer,
            token_counts_pointer,
            sequence_slots_pointer,
        ] = &mut sequence_pointers;
        let [
            token_count_argument,
            sequence_slot_count_argument,
            query_key_head_count_argument,
            key_dimension_argument,
            value_dimension_argument,
        ] = &mut counts;
        let [value_head_fragments_pointer, chunk_key_fragments_pointer] = &mut fragment_addresses;
        let [
            fragments_per_sequence_slot_argument,
            first_value_head_fragment_argument,
            first_open_chunk_rows_fragment_argument,
            first_open_chunk_keys_fragment_argument,
        ] = &mut fragment_counts;

        let mut mid_segment_snapshot_saves_argument = mid_segment_snapshot_saves.kernel_parameter();
        let mut kernel_parameters = vec![
            ptr::from_mut(queries_pointer).cast(),
            ptr::from_mut(keys_pointer).cast(),
            ptr::from_mut(values_pointer).cast(),
            ptr::from_mut(value_row_column_count_argument).cast(),
            ptr::from_mut(first_value_column_argument).cast(),
            ptr::from_mut(token_gates_pointer).cast(),
            ptr::from_mut(residual_weights_pointer).cast(),
            ptr::from_mut(query_coefficients_pointer).cast(),
            ptr::from_mut(decays_to_chunk_end_pointer).cast(),
            ptr::from_mut(decays_since_chunk_start_pointer).cast(),
            ptr::from_mut(token_positions_pointer).cast(),
            ptr::from_mut(token_starts_pointer).cast(),
            ptr::from_mut(token_counts_pointer).cast(),
            ptr::from_mut(sequence_slots_pointer).cast(),
            ptr::from_mut(token_count_argument).cast(),
            ptr::from_mut(sequence_slot_count_argument).cast(),
            ptr::from_mut(query_key_head_count_argument).cast(),
            ptr::from_mut(key_dimension_argument).cast(),
            ptr::from_mut(value_dimension_argument).cast(),
            ptr::from_mut(value_head_fragments_pointer).cast(),
            ptr::from_mut(chunk_key_fragments_pointer).cast(),
            ptr::from_mut(fragments_per_sequence_slot_argument).cast(),
            ptr::from_mut(first_value_head_fragment_argument).cast(),
            ptr::from_mut(first_open_chunk_rows_fragment_argument).cast(),
            ptr::from_mut(first_open_chunk_keys_fragment_argument).cast(),
        ];

        if planned.kernel == CudaKernel::GatedDeltaRuleHeads {
            kernel_parameters.push((&raw mut mid_segment_snapshot_saves_argument).cast());
        }

        kernel_parameters.push((&raw mut outputs_pointer).cast());

        self.launch(planned, &mut kernel_parameters)
    }

    pub(crate) fn launch_gated_rms_norm_rows(
        &self,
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
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        let column_count = column_count.get();
        let mut row_count_argument = token_count.get().saturating_mul(heads_per_token.get());
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut gate_rows_pointer = gate_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon_argument = epsilon;
        let mut column_count_argument = column_count;
        let mut output_rows_pointer = output_rows.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch(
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

    pub(crate) fn launch_gather_embedding_rows(
        &self,
        gather_embedding_rows: GatherEmbeddingRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        self.launch_gather(gather_embedding_rows, planned)
    }

    pub(crate) fn launch_gather_f32_embedding_rows(
        &self,
        gather_f32_embedding_rows: GatherEmbeddingRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        self.launch_gather(gather_f32_embedding_rows, planned)
    }

    pub(crate) fn launch_gptq_kernel(
        &self,
        launch: GptqKernelLaunch,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        match launch {
            GptqKernelLaunch::AccumulateGptqBlockErrorsIntoPendingUpdates(arguments) => {
                self.launch_accumulate_gptq_block_errors_into_pending_updates(arguments, planned)
            }
            GptqKernelLaunch::FactorCholeskyDiagonalBlock(arguments) => {
                self.launch_factor_cholesky_diagonal_block(arguments, planned)
            }
            GptqKernelLaunch::RoundDoublesToFloats(arguments) => {
                self.launch_round_doubles_to_floats(arguments, planned)
            }
            GptqKernelLaunch::SweepGptqColumnBlock(arguments) => {
                self.launch_sweep_gptq_column_block(arguments, planned)
            }
            GptqKernelLaunch::SolveCholeskyPanel(block)
            | GptqKernelLaunch::UpdateCholeskyTrailingRows(block) => {
                self.launch_with_cholesky_block_arguments(block, planned)
            }
        }
    }

    pub(crate) fn launch_group_expert_assignments(
        &self,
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
            expert_tiles:
                ExpertTiles {
                    experts: tile_experts,
                    first_rows: tile_first_rows,
                    row_counts: tile_row_counts,
                    count: tile_count,
                },
        }: GroupExpertAssignments,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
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

        self.launch(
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

    /// # Errors
    ///
    /// Returns the [`CudaKernelsError`] of a context that cannot be made current, or of a kernel that is not loaded, cannot be launched or does not complete.
    pub(crate) fn launch_highest_vocabulary_logit_rows(
        &self,
        HighestVocabularyLogitRows {
            logit_rows,
            vocabulary_token_bits,
            logit_row_width,
            highest_logits,
            ..
        }: HighestVocabularyLogitRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut logit_rows_pointer = logit_rows.device_pointer;
        let mut vocabulary_token_bits_pointer = vocabulary_token_bits.device_pointer;
        let mut token_count_argument = logit_row_width.get();
        let mut highest_logits_pointer = highest_logits.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut logit_rows_pointer).cast(),
                (&raw mut vocabulary_token_bits_pointer).cast(),
                (&raw mut token_count_argument).cast(),
                (&raw mut highest_logits_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_kernel(
        &self,
        launch: &KernelLaunch,
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        match *launch {
            KernelLaunch::Calibration(launch) => self.launch_calibration_kernel(launch, planned),
            KernelLaunch::AddRmsNormAndQuantizeRows(arguments) => {
                self.launch_add_rms_norm_and_quantize_rows(arguments, planned, dependent_launch)
            }
            KernelLaunch::AddRmsNormRows(arguments) => {
                self.launch_add_rms_norm_rows(arguments, planned, dependent_launch)
            }
            KernelLaunch::AttendHeads(arguments) => self.launch_attend_heads(&arguments, planned),
            KernelLaunch::CombineExpertOutputs(arguments) => {
                self.launch_combine_expert_outputs(arguments, planned)
            }
            KernelLaunch::DeriveRotaryCosinesAndSines(arguments) => {
                self.launch_derive_rotary_cosines_and_sines(arguments, planned)
            }
            KernelLaunch::F32AffineRows(arguments) => {
                self.launch_f32_affine_rows(arguments, planned)
            }
            KernelLaunch::F32LayerNormRows(arguments) => {
                self.launch_f32_layer_norm_rows(arguments, planned)
            }
            KernelLaunch::F32WeightLogitRows(arguments) => {
                self.launch_f32_weight_logit_rows(arguments, planned)
            }
            KernelLaunch::PairedFp8E4m3AndBf16Projections(arguments) => self
                .launch_paired_fp8_e4m3_and_bf16_projections_encoding_tensor_maps(
                    arguments, planned,
                ),
            KernelLaunch::Fp8E4m3LinearRows(arguments) => {
                self.launch_fp8_e4m3_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            KernelLaunch::Fp8E4m3SplitOutputLinearRows(arguments) => self
                .launch_fp8_e4m3_split_output_linear_rows_encoding_tensor_maps(arguments, planned),
            KernelLaunch::GatedDeltaRuleHeads(arguments) => {
                self.launch_gated_delta_rule_heads(&arguments, planned)
            }
            KernelLaunch::GatedRmsNormRows(arguments) => {
                self.launch_gated_rms_norm_rows(arguments, planned, dependent_launch)
            }
            KernelLaunch::GatherEmbeddingRows(arguments) => {
                self.launch_gather_embedding_rows(arguments, planned)
            }
            KernelLaunch::GatherF32EmbeddingRows(arguments) => {
                self.launch_gather_f32_embedding_rows(arguments, planned)
            }
            KernelLaunch::GroupExpertAssignments(arguments) => {
                self.launch_group_expert_assignments(arguments, planned)
            }
            KernelLaunch::LayerNormRows(arguments) => {
                self.launch_layer_norm_rows(arguments, planned)
            }
            KernelLaunch::LinearRows(arguments) => {
                self.launch_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            KernelLaunch::LogitRows(arguments) => self.launch_projection(arguments, planned),
            KernelLaunch::LowRankUpdatedLinearRows(arguments) => {
                self.launch_low_rank_updated_linear_rows(arguments, planned)
            }
            KernelLaunch::NormalizeAndRotateAttentionHeads(arguments) => {
                self.launch_normalize_and_rotate_attention_heads(arguments, planned)
            }
            KernelLaunch::Nvfp4ExpertLinearRows(arguments) => {
                self.launch_nvfp4_expert_linear_rows(arguments, planned)
            }
            KernelLaunch::Nvfp4LinearRows(arguments) => {
                self.launch_nvfp4_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            KernelLaunch::QuantizeFp8E4m3TokenRows(arguments) => {
                self.launch_quantize_fp8_e4m3_token_rows(arguments, planned, dependent_launch)
            }
            KernelLaunch::SwigluAndQuantizeNvfp4GroupedRows(arguments) => {
                self.launch_swiglu_and_quantize_nvfp4_grouped_rows(arguments, planned)
            }
            KernelLaunch::QuantizeNvfp4TokenRows(arguments) => {
                self.launch_quantize_nvfp4_token_rows(arguments, planned)
            }
            KernelLaunch::RmsNormRows(arguments) => {
                self.launch_rms_norm_rows(arguments, planned, dependent_launch)
            }

            KernelLaunch::SplitOutputLinearRows(arguments) => {
                self.launch_split_output_linear_rows_encoding_tensor_maps(arguments, planned)
            }
            KernelLaunch::RouteTokens(arguments) => self.launch_route_tokens(arguments, planned),
            KernelLaunch::SigmoidGateElements(arguments) => {
                self.launch_sigmoid_gate_elements(arguments, planned)
            }
            KernelLaunch::SwigluAndQuantizeNvfp4Rows(arguments) => {
                self.launch_swiglu_and_quantize_nvfp4_rows(arguments, planned, dependent_launch)
            }
            KernelLaunch::SwigluRows(arguments) => {
                self.launch_swiglu_rows(arguments, planned, dependent_launch)
            }
            KernelLaunch::WriteKvCells(arguments) => self.launch_write_kv_cells(arguments, planned),
        }
    }

    pub(crate) fn launch_layer_norm_rows(
        &self,
        layer_norm_rows: LayerNormRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        self.launch_layer_norm(layer_norm_rows, planned)
    }

    pub(crate) fn launch_linear_rows(
        &self,
        arguments: LinearRows,
        tensor_maps: Option<&RowGridOperandTensorMaps>,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        if planned.kernel == CudaKernel::LinearMmaLargeRowGridTilesStagedByTma {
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
                .ok_or(CudaKernelsError::LinearRowsTensorMapsAbsent)
                .and_then(|mut tensor_maps_argument| {
                    self.launch(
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
            self.launch_projection(arguments, planned)
        }
    }

    pub(crate) fn launch_low_rank_updated_linear_rows(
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
        }: LowRankUpdatedLinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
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

        self.launch(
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

    pub(crate) fn launch_normalize_and_rotate_attention_heads(
        &self,
        NormalizeAndRotateAttentionHeads {
            query_heads,
            key_heads,
            rotary_cosines,
            rotary_sines,
            head_column_count,
            rotated_pair_count,
            ..
        }: NormalizeAndRotateAttentionHeads,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut query_input_rows_pointer = query_heads.input_rows.device_pointer;
        let mut key_input_rows_pointer = key_heads.input_rows.device_pointer;
        let mut query_scale_pointer = query_heads.scale.device_pointer;
        let mut key_scale_pointer = key_heads.scale.device_pointer;
        let mut query_epsilon = query_heads.epsilon;
        let mut key_epsilon = key_heads.epsilon;
        let mut rotary_cosines_pointer = rotary_cosines.device_pointer;
        let mut rotary_sines_pointer = rotary_sines.device_pointer;
        let mut query_head_count = query_heads.head_count.get();
        let mut key_value_head_count = key_heads.head_count.get();
        let mut head_column_count = head_column_count.get();
        let mut rotated_pair_count = rotated_pair_count.get();
        let mut query_output_rows_pointer = query_heads.output_rows.device_pointer;
        let mut key_output_rows_pointer = key_heads.output_rows.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut query_input_rows_pointer).cast(),
                (&raw mut key_input_rows_pointer).cast(),
                (&raw mut query_scale_pointer).cast(),
                (&raw mut key_scale_pointer).cast(),
                (&raw mut query_epsilon).cast(),
                (&raw mut key_epsilon).cast(),
                (&raw mut rotary_cosines_pointer).cast(),
                (&raw mut rotary_sines_pointer).cast(),
                (&raw mut query_head_count).cast(),
                (&raw mut key_value_head_count).cast(),
                (&raw mut head_column_count).cast(),
                (&raw mut rotated_pair_count).cast(),
                (&raw mut query_output_rows_pointer).cast(),
                (&raw mut key_output_rows_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_normalize_delta_rule_heads_and_derive_chunk_coefficients(
        &self,
        &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients {
            query_columns:
                TokenRowColumns {
                    rows: input_rows,
                    row_column_count,
                    first_column: first_query_column,
                },
            first_key_column,
            token_gates,
            token_positions,
            token_count,
            sequences:
                SlottedSequences {
                    token_starts,
                    token_counts,
                    sequence_slots,
                    sequence_count,
                },
            chunks:
                SegmentChunks {
                    chunks: delta_rule_chunks,
                    ..
                },
            states:
                DeltaRuleStates {
                    fragments:
                        RecurrentStateFragments {
                            addresses,
                            sequence_slot_count,
                            fragments_per_sequence_slot,
                            ..
                        },
                    first_open_chunk_rows_fragment,
                    first_open_chunk_keys_fragment,
                    value_head_count,
                    key_dimension,
                    value_dimension,
                    ..
                },
            normalization:
                DeltaRuleHeadNormalization {
                    epsilon,
                    query_scale,
                },
            normalized_queries,
            normalized_keys,
            chunk_coefficients:
                DeltaRuleChunkCoefficients {
                    residual_weights,
                    query_coefficients,
                    decays_to_chunk_end,
                    decays_since_chunk_start,
                },
        }: &NormalizeDeltaRuleHeadsAndDeriveChunkCoefficients,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut columns = [row_column_count.get(), first_query_column, first_key_column];
        let mut normalization_arguments = [epsilon, query_scale];
        let mut token_gates_pointer = token_gates.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut token_starts_pointer = token_starts.device_pointer;
        let mut token_counts_pointer = token_counts.device_pointer;
        let mut sequence_slots_pointer = sequence_slots.device_pointer;
        let mut delta_rule_chunks_pointer = delta_rule_chunks.device_pointer;
        let mut counts = [
            token_count.get(),
            sequence_count.get(),
            sequence_slot_count.get(),
            value_head_count.get(),
            key_dimension.get(),
            value_dimension.get(),
        ];
        let mut fragment_addresses = [addresses.device_pointer, addresses.device_pointer];
        let mut fragment_counts = [
            fragments_per_sequence_slot.get(),
            first_open_chunk_rows_fragment,
            first_open_chunk_keys_fragment,
        ];
        let mut output_pointers = [
            normalized_queries.device_pointer,
            normalized_keys.device_pointer,
            residual_weights.device_pointer,
            query_coefficients.device_pointer,
            decays_to_chunk_end.device_pointer,
            decays_since_chunk_start.device_pointer,
        ];
        let [
            row_column_count_argument,
            first_query_column_argument,
            first_key_column_argument,
        ] = &mut columns;
        let [epsilon_argument, query_scale_argument] = &mut normalization_arguments;
        let [
            token_count_argument,
            sequence_count_argument,
            sequence_slot_count_argument,
            value_head_count_argument,
            key_dimension_argument,
            value_dimension_argument,
        ] = &mut counts;
        let [open_chunk_fragments_pointer, chunk_key_fragments_pointer] = &mut fragment_addresses;
        let [
            fragments_per_sequence_slot_argument,
            first_open_chunk_rows_fragment_argument,
            first_open_chunk_keys_fragment_argument,
        ] = &mut fragment_counts;
        let [
            normalized_queries_pointer,
            normalized_keys_pointer,
            residual_weights_pointer,
            query_coefficients_pointer,
            decays_to_chunk_end_pointer,
            decays_since_chunk_start_pointer,
        ] = &mut output_pointers;

        self.launch(
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                ptr::from_mut(row_column_count_argument).cast(),
                ptr::from_mut(first_query_column_argument).cast(),
                ptr::from_mut(first_key_column_argument).cast(),
                ptr::from_mut(epsilon_argument).cast(),
                ptr::from_mut(query_scale_argument).cast(),
                (&raw mut token_gates_pointer).cast(),
                (&raw mut token_positions_pointer).cast(),
                (&raw mut token_starts_pointer).cast(),
                (&raw mut token_counts_pointer).cast(),
                (&raw mut sequence_slots_pointer).cast(),
                (&raw mut delta_rule_chunks_pointer).cast(),
                ptr::from_mut(token_count_argument).cast(),
                ptr::from_mut(sequence_count_argument).cast(),
                ptr::from_mut(sequence_slot_count_argument).cast(),
                ptr::from_mut(value_head_count_argument).cast(),
                ptr::from_mut(key_dimension_argument).cast(),
                ptr::from_mut(value_dimension_argument).cast(),
                ptr::from_mut(open_chunk_fragments_pointer).cast(),
                ptr::from_mut(chunk_key_fragments_pointer).cast(),
                ptr::from_mut(fragments_per_sequence_slot_argument).cast(),
                ptr::from_mut(first_open_chunk_rows_fragment_argument).cast(),
                ptr::from_mut(first_open_chunk_keys_fragment_argument).cast(),
                ptr::from_mut(normalized_queries_pointer).cast(),
                ptr::from_mut(normalized_keys_pointer).cast(),
                ptr::from_mut(residual_weights_pointer).cast(),
                ptr::from_mut(query_coefficients_pointer).cast(),
                ptr::from_mut(decays_to_chunk_end_pointer).cast(),
                ptr::from_mut(decays_since_chunk_start_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_nvfp4_expert_linear_rows(
        &self,
        Nvfp4ExpertLinearRows {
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
        }: Nvfp4ExpertLinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let input_column_count = input_row_bytes.columns();

        let Nvfp4QuantizedRows {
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
            Nvfp4ExpertInputRows::GroupedRows(_) => self.launch(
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

                self.launch(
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

    pub(crate) fn launch_nvfp4_linear_rows(
        &self,
        Nvfp4LinearRows {
            input_rows:
                Nvfp4QuantizedRows {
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
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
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

        if planned.kernel == CudaKernel::Nvfp4LinearMmaRowGridTilesStagedByTma {
            tensor_maps
                .copied()
                .ok_or(CudaKernelsError::Nvfp4LinearTensorMapsAbsent)
                .and_then(
                    |Nvfp4LinearTensorMaps {
                         input: mut input_maps,
                         weight: mut weight_maps,
                     }| {
                        self.launch(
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
            self.launch(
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

    pub(crate) fn launch_paired_fp8_e4m3_and_bf16_projections(
        &self,
        PairedFp8E4m3AndBf16Projections {
            fp8_e4m3:
                Fp8E4m3SplitOutputLinearRows {
                    input_rows:
                        Fp8E4m3TokenRows {
                            code_rows: input_code_rows,
                            token_scales,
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
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_code_rows_pointer = input_code_rows.device_pointer;
        let mut token_scales_pointer = token_scales.device_pointer;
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

        if planned.kernel == CudaKernel::PairedFp8E4m3AndBf16ProjectionsMmaRowGridTilesStagedByTma {
            let mut fp8_e4m3_tensor_maps_argument = fp8_e4m3;
            let mut bf16_tensor_maps_argument = bf16;

            self.launch(
                planned,
                &mut [
                    (&raw mut fp8_e4m3_tensor_maps_argument).cast(),
                    (&raw mut token_scales_pointer).cast(),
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
            self.launch(
                planned,
                &mut [
                    (&raw mut input_code_rows_pointer).cast(),
                    (&raw mut token_scales_pointer).cast(),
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

    pub(crate) fn launch_projection(
        &self,
        LinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_column_count,
            output_rows,
        }: LinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_column_count.get();
        let mut row_count_argument = row_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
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

    pub(crate) fn launch_quantize_fp8_e4m3_token_rows(
        &self,
        QuantizeFp8E4m3TokenRows {
            input_rows,
            column_count,
            quantized_rows:
                Fp8E4m3TokenRows {
                    code_rows,
                    token_scales,
                },
            ..
        }: QuantizeFp8E4m3TokenRows,
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut code_rows_pointer = code_rows.device_pointer;
        let mut token_scales_pointer = token_scales.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch(
            planned,
            &mut [
                (&raw mut input_rows_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut code_rows_pointer).cast(),
                (&raw mut token_scales_pointer).cast(),
                (&raw mut dependent_launch_argument).cast(),
            ],
        )
    }

    pub(crate) fn launch_quantize_nvfp4_token_rows(
        &self,
        QuantizeNvfp4TokenRows {
            input_rows,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows:
                Nvfp4QuantizedRows {
                    packed_code_rows,
                    block_scale_rows,
                },
        }: QuantizeNvfp4TokenRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let column_count = row_bytes.columns();

        let mut input_rows_pointer = input_rows.device_pointer;
        let mut row_count_argument = token_count.get();
        let mut column_count_argument = column_count.get();
        let mut input_global_scale_pointer = input_global_scale.device_pointer;
        let mut packed_code_rows_pointer = packed_code_rows.device_pointer;
        let mut block_scale_rows_pointer = block_scale_rows.device_pointer;

        self.launch(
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

    pub(crate) fn launch_rms_norm_rows(
        &self,
        RmsNormRows {
            input_rows,
            scale,
            epsilon,
            column_count,
            output_rows,
            ..
        }: RmsNormRows,
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut scale_pointer = scale.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        let mut dependent_launch_argument = dependent_launch.kernel_parameter();
        self.launch(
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

    pub(crate) fn launch_round_doubles_to_floats(
        &self,
        RoundDoublesToFloats {
            doubles,
            element_count,
            floats,
        }: RoundDoublesToFloats,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut doubles_pointer = doubles.device_pointer;
        let mut element_count_argument = element_count.get();
        let mut floats_pointer = floats.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut doubles_pointer).cast(),
                (&raw mut element_count_argument).cast(),
                (&raw mut floats_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_route_tokens(
        &self,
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
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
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

        self.launch(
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

    pub(crate) fn launch_scatter_rows(
        &self,
        ScatterRows {
            rows,
            column_count,
            destination_row_indices,
            destination_rows,
            destination_row_count,
            ..
        }: ScatterRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut rows_pointer = rows.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut destination_row_indices_pointer = destination_row_indices.device_pointer;
        let mut destination_rows_pointer = destination_rows.device_pointer;
        let mut destination_row_count_argument = destination_row_count.get();

        self.launch(
            planned,
            &mut [
                (&raw mut rows_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut destination_row_indices_pointer).cast(),
                (&raw mut destination_rows_pointer).cast(),
                (&raw mut destination_row_count_argument).cast(),
            ],
        )
    }

    pub(crate) fn launch_sigmoid_gate_elements(
        &self,
        SigmoidGateElements {
            values,
            gates,
            element_count,
            output,
        }: SigmoidGateElements,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        self.launch_element_pair([values, gates, output], element_count, planned)
    }

    pub(crate) fn launch_split_output_linear_rows(
        &self,
        SplitOutputLinearRows {
            input_rows,
            weight,
            row_count,
            input_column_count,
            output_segments,
        }: SplitOutputLinearRows,
        tensor_maps: Option<&RowGridOperandTensorMaps>,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut input_column_count_argument = input_column_count.get();
        let mut output_column_count_argument = output_segments.output_column_count().get();
        let mut row_count_argument = row_count.get();
        let mut output_segments_argument = output_segments.kernel_parameter();

        if planned.kernel == CudaKernel::SplitOutputLinearMmaLargeRowGridTilesStagedByTma {
            return tensor_maps
                .copied()
                .ok_or(CudaKernelsError::SplitOutputLinearRowsTensorMapsAbsent)
                .and_then(|mut tensor_maps_argument| {
                    self.launch(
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

        self.launch(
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

    pub(crate) fn launch_sweep_gptq_column_block(
        &self,
        SweepGptqColumnBlock {
            hessian_upper_cholesky_factor,
            column_count,
            row_count,
            block_start,
            block_end,
            unswept_weights_and_swept_errors,
            pending_updates,
            group_scales,
            scales_per_row,
            columns_per_scale,
            column_of_each_position,
            codes,
            ..
        }: SweepGptqColumnBlock,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut hessian_upper_cholesky_factor_pointer =
            hessian_upper_cholesky_factor.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut row_count_argument = row_count.get();
        let mut block_start_argument = block_start;
        let mut block_end_argument = block_end.get();
        let mut unswept_weights_and_swept_errors_pointer =
            unswept_weights_and_swept_errors.device_pointer;
        let mut pending_updates_pointer = pending_updates.device_pointer;
        let mut group_scales_pointer = group_scales.device_pointer;
        let mut scales_per_row_argument = scales_per_row.get();
        let mut columns_per_scale_argument = columns_per_scale.get();
        let mut column_of_each_position_pointer = column_of_each_position.device_pointer;
        let mut codes_pointer = codes.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut hessian_upper_cholesky_factor_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut row_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
                (&raw mut unswept_weights_and_swept_errors_pointer).cast(),
                (&raw mut pending_updates_pointer).cast(),
                (&raw mut group_scales_pointer).cast(),
                (&raw mut scales_per_row_argument).cast(),
                (&raw mut columns_per_scale_argument).cast(),
                (&raw mut column_of_each_position_pointer).cast(),
                (&raw mut codes_pointer).cast(),
            ],
        )
    }

    pub(crate) fn launch_swiglu_and_quantize_nvfp4_grouped_rows(
        &self,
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
                Nvfp4QuantizedRows {
                    packed_code_rows,
                    block_scale_rows,
                },
            ..
        }: SwigluAndQuantizeNvfp4GroupedRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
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

        self.launch(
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

    pub(crate) fn launch_swiglu_and_quantize_nvfp4_rows(
        &self,
        SwigluAndQuantizeNvfp4Rows {
            gate,
            up,
            token_count,
            row_bytes,
            input_global_scale,
            quantized_rows:
                Nvfp4QuantizedRows {
                    packed_code_rows,
                    block_scale_rows,
                },
        }: SwigluAndQuantizeNvfp4Rows,
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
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
        self.launch(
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

    pub(crate) fn launch_swiglu_rows(
        &self,
        SwigluRows {
            gate,
            up,
            column_count,
            output_rows,
            ..
        }: SwigluRows,
        planned: PlannedKernelLaunch,
        dependent_launch: DependentLaunch,
    ) -> Result<(), CudaKernelsError> {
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
        self.launch(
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

    pub(crate) fn launch_write_kv_cells(
        &self,
        WriteKvCells {
            new_keys,
            new_values,
            kv_cells:
                KvCells {
                    key_cells,
                    value_cells,
                    kv_page_count,
                    elements_per_kv_page,
                    tokens_per_page,
                    element,
                    ..
                },
            token_key_ranges:
                TokenKeyRanges {
                    page_table,
                    page_table_entry_count,
                    token_page_table_offsets,
                    token_positions,
                },
            ..
        }: WriteKvCells,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut new_keys_pointer = new_keys.device_pointer;
        let mut new_values_pointer = new_values.device_pointer;
        let mut page_table_pointer = page_table.device_pointer;
        let mut page_table_entry_count_argument = page_table_entry_count.get();
        let mut token_page_table_offsets_pointer = token_page_table_offsets.device_pointer;
        let mut token_positions_pointer = token_positions.device_pointer;
        let mut tokens_per_page_argument = tokens_per_page.get();
        let mut kv_page_count_argument = kv_page_count.get();
        let mut elements_per_kv_page_argument = elements_per_kv_page.get();
        let mut key_cells_pointer = key_cells.device_pointer;
        let mut value_cells_pointer = value_cells.device_pointer;
        let mut cache_scale_pointers = element.scale_device_pointers();
        let mut kernel_parameters: Vec<*mut c_void> = vec![
            (&raw mut new_keys_pointer).cast(),
            (&raw mut new_values_pointer).cast(),
            (&raw mut page_table_pointer).cast(),
            (&raw mut page_table_entry_count_argument).cast(),
            (&raw mut token_page_table_offsets_pointer).cast(),
            (&raw mut token_positions_pointer).cast(),
            (&raw mut tokens_per_page_argument).cast(),
            (&raw mut kv_page_count_argument).cast(),
            (&raw mut elements_per_kv_page_argument).cast(),
            (&raw mut key_cells_pointer).cast(),
            (&raw mut value_cells_pointer).cast(),
        ];

        kernel_parameters.extend(
            cache_scale_pointers
                .iter_mut()
                .map(|pointer| ptr::from_mut(pointer).cast::<c_void>()),
        );

        self.launch(planned, &mut kernel_parameters)
    }

    pub(crate) const fn resident_thread_capacity(&self) -> NonZeroU32 {
        self.resident_thread_capacity
    }

    fn launch(
        &self,
        PlannedKernelLaunch {
            kernel,
            shape:
                LaunchShape {
                    block_count_x,
                    block_count_y,
                    threads_per_block,
                },
        }: PlannedKernelLaunch,
        kernel_parameters: &mut [*mut c_void],
    ) -> Result<(), CudaKernelsError> {
        self.loaded_kernels
            .get(kernel.ordinal())
            .ok_or(CudaKernelsError::KernelAbsentFromLoadedKernels { kernel })
            .and_then(
                |&LoadedKernel {
                     function,
                     dynamic_shared_memory_bytes,
                     ..
                 }| {
                    self.device
                        .make_current()
                        .map_err(CudaKernelsError::ContextNotMadeCurrent)
                        .and_then(|()| {
                            let mut programmatic_stream_serialization =
                                ProgrammaticStreamSerializationAttribute::allowed();
                            let launch_config = CuLaunchConfig {
                                grid_dimension_x: block_count_x,
                                grid_dimension_y: block_count_y,
                                grid_dimension_z: 1,
                                block_dimension_x: threads_per_block,
                                block_dimension_y: 1,
                                block_dimension_z: 1,
                                shared_memory_bytes: dynamic_shared_memory_bytes,
                                stream: ptr::null_mut(),
                                attributes: &raw mut programmatic_stream_serialization,
                                attribute_count: 1,
                            };
                            let status = CudaStatus {
                                code: unsafe {
                                    cu_launch_kernel_ex(
                                        &raw const launch_config,
                                        function,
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
                },
            )
    }

    fn launch_element_pair(
        &self,
        [first, second, output]: [CudaDeviceRegion; 3],
        element_count: NonZeroU32,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let element_count = element_count.get();
        let mut first_pointer = first.device_pointer;
        let mut second_pointer = second.device_pointer;
        let mut element_count_argument = element_count;
        let mut output_pointer = output.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut first_pointer).cast(),
                (&raw mut second_pointer).cast(),
                (&raw mut element_count_argument).cast(),
                (&raw mut output_pointer).cast(),
            ],
        )
    }

    fn launch_fp8_e4m3_linear_rows_encoding_tensor_maps(
        &self,
        arguments: Fp8E4m3LinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(CudaTensorMap::encoded)
            .and_then(|tensor_maps| {
                self.launch_fp8_e4m3_linear_rows(arguments, &tensor_maps, planned)
            })
    }

    fn launch_fp8_e4m3_split_output_linear_rows_encoding_tensor_maps(
        &self,
        arguments: Fp8E4m3SplitOutputLinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(CudaTensorMap::encoded)
            .and_then(|tensor_maps| {
                self.launch_fp8_e4m3_split_output_linear_rows(arguments, &tensor_maps, planned)
            })
    }

    fn launch_gather(
        &self,
        GatherEmbeddingRows {
            embedding_rows,
            embedding_row_count,
            column_count,
            token_ids,
            gathered_rows,
            ..
        }: GatherEmbeddingRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut embedding_rows_pointer = embedding_rows.device_pointer;
        let mut embedding_row_count = embedding_row_count.get();
        let mut column_count = column_count.get();
        let mut token_ids_pointer = token_ids.device_pointer;
        let mut gathered_rows_pointer = gathered_rows.device_pointer;

        self.launch(
            planned,
            &mut [
                (&raw mut embedding_rows_pointer).cast(),
                (&raw mut embedding_row_count).cast(),
                (&raw mut column_count).cast(),
                (&raw mut token_ids_pointer).cast(),
                (&raw mut gathered_rows_pointer).cast(),
            ],
        )
    }

    fn launch_layer_norm(
        &self,
        LayerNormRows {
            input_rows,
            weight,
            bias,
            epsilon,
            column_count,
            output_rows,
            ..
        }: LayerNormRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut input_rows_pointer = input_rows.device_pointer;
        let mut weight_pointer = weight.device_pointer;
        let mut bias_pointer = bias.device_pointer;
        let mut epsilon = epsilon;
        let mut column_count = column_count.get();
        let mut output_rows_pointer = output_rows.device_pointer;

        self.launch(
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

    fn launch_linear_rows_encoding_tensor_maps(
        &self,
        arguments: LinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps_if_wide_enough_for_large_calls(CudaTensorMap::encoded)
            .and_then(|tensor_maps| {
                self.launch_linear_rows(arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_nvfp4_linear_rows_encoding_tensor_maps(
        &self,
        arguments: Nvfp4LinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(CudaTensorMap::encoded)
            .and_then(|tensor_maps| {
                self.launch_nvfp4_linear_rows(arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_paired_fp8_e4m3_and_bf16_projections_encoding_tensor_maps(
        &self,
        arguments: PairedFp8E4m3AndBf16Projections,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps(CudaTensorMap::encoded)
            .and_then(|tensor_maps| {
                self.launch_paired_fp8_e4m3_and_bf16_projections(arguments, &tensor_maps, planned)
            })
    }

    fn launch_split_output_linear_rows_encoding_tensor_maps(
        &self,
        arguments: SplitOutputLinearRows,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        arguments
            .tensor_maps_if_wide_enough_for_large_calls(CudaTensorMap::encoded)
            .and_then(|tensor_maps| {
                self.launch_split_output_linear_rows(arguments, tensor_maps.as_ref(), planned)
            })
    }

    fn launch_with_cholesky_block_arguments(
        &self,
        CholeskyBlock {
            matrix,
            column_count,
            block_start,
            block_end,
        }: CholeskyBlock,
        planned: PlannedKernelLaunch,
    ) -> Result<(), CudaKernelsError> {
        let mut matrix_pointer = matrix.device_pointer;
        let mut column_count_argument = column_count.get();
        let mut block_start_argument = block_start;
        let mut block_end_argument = block_end.get();

        self.launch(
            planned,
            &mut [
                (&raw mut matrix_pointer).cast(),
                (&raw mut column_count_argument).cast(),
                (&raw mut block_start_argument).cast(),
                (&raw mut block_end_argument).cast(),
            ],
        )
    }

    fn load_kernel(
        device: &CudaDevice,
        kernel: CudaKernel,
    ) -> Result<LoadedKernel, CudaKernelsError> {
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

                function_status.is_success().then_some(function).ok_or(
                    CudaKernelsError::KernelFunctionNotFound {
                        kernel,
                        status: function_status,
                    },
                )
            })
            .and_then(|function| {
                match kernel.dynamic_shared_memory() {
                    KernelDynamicSharedMemory::Unused => Ok(0),
                    KernelDynamicSharedMemory::SizedByModuleSymbol => {
                        Self::module_dynamic_shared_memory_bytes(device, kernel, module).and_then(
                            |bytes| {
                                Self::raise_dynamic_shared_memory_limit(kernel, function, bytes)
                            },
                        )
                    }
                }
                .map(|dynamic_shared_memory_bytes| LoadedKernel {
                    kernel,
                    module,
                    function,
                    dynamic_shared_memory_bytes,
                })
            })
    }

    fn module_dynamic_shared_memory_bytes(
        device: &CudaDevice,
        kernel: CudaKernel,
        module: *mut c_void,
    ) -> Result<c_uint, CudaKernelsError> {
        let mut device_pointer: u64 = 0;
        let mut symbol_storage_byte_count: usize = 0;
        let mut size_bytes = [0_u8; size_of::<c_uint>()];
        let status = CudaStatus {
            code: unsafe {
                cu_module_get_global(
                    &raw mut device_pointer,
                    &raw mut symbol_storage_byte_count,
                    module,
                    DYNAMIC_SHARED_MEMORY_BYTES_SYMBOL.as_ptr(),
                )
            },
        };

        status
            .is_success()
            .then_some(())
            .ok_or(CudaKernelsError::DynamicSharedMemoryBytesSymbolNotFound { kernel, status })
            .and_then(|()| {
                (symbol_storage_byte_count == size_bytes.len())
                    .then_some(())
                    .ok_or(
                        CudaKernelsError::DynamicSharedMemoryBytesSymbolStorageSizeMismatch {
                            kernel,
                            symbol_storage_byte_count,
                            expected_symbol_storage_byte_count: size_bytes.len(),
                        },
                    )
            })
            .and_then(|()| {
                device
                    .copy_from_device(
                        &CudaDeviceRegion {
                            device_pointer,
                            byte_count: symbol_storage_byte_count,
                        },
                        0,
                        &mut size_bytes,
                    )
                    .map_err(CudaKernelsError::DynamicSharedMemoryBytesNotRead)
            })
            .map(|()| c_uint::from_ne_bytes(size_bytes))
    }

    fn raise_dynamic_shared_memory_limit(
        kernel: CudaKernel,
        function: *mut c_void,
        bytes: c_uint,
    ) -> Result<c_uint, CudaKernelsError> {
        c_int::try_from(bytes)
            .ok()
            .ok_or(
                CudaKernelsError::DynamicSharedMemoryBytesNotRepresentableAsAttributeValue {
                    kernel,
                    bytes,
                },
            )
            .and_then(|attribute_value| {
                let status = CudaStatus {
                    code: unsafe {
                        cu_func_set_attribute(
                            function,
                            MAX_DYNAMIC_SHARED_SIZE_BYTES_ATTRIBUTE_ID,
                            attribute_value,
                        )
                    },
                };

                status.is_success().then_some(bytes).ok_or(
                    CudaKernelsError::DynamicSharedMemoryLimitNotRaised {
                        kernel,
                        bytes,
                        status,
                    },
                )
            })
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

    fn validated_gptq_launch(&self, launch: GptqKernelLaunch) -> Result<(), CudaKernelsError> {
        let planned = launch.planned_launch(launch.fixed_launch_shape());

        launch
            .validate()
            .and_then(|()| self.launch_gptq_kernel(launch, planned))
            .and_then(|()| self.await_kernel(planned.kernel))
    }

    fn validated_launch(&self, launch: &KernelLaunch) -> Result<(), CudaKernelsError> {
        let fixed_shape = launch.fixed_launch_shape();
        let planned = launch.planned_launch(fixed_shape);

        launch
            .validate(fixed_shape)
            .and_then(|()| self.launch_kernel(launch, planned, DependentLaunch::AtCompletion))
            .and_then(|()| self.await_kernel(planned.kernel))
    }
}
