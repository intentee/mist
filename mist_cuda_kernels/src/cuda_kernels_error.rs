use std::num::NonZeroU32;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_batch_dimension_expressions::batch_dimension_expressions_error::BatchDimensionExpressionsError;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_tensor_map_byte_rows::CudaTensorMapByteRows;
use mist_cuda_embedding_lookup_kernels::embedding_lookup_kernels_error::EmbeddingLookupKernelsError;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_buffer_argument_checks::kernel_buffer_argument_check_error::KernelBufferArgumentCheckError;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels_error::LogitArgmaxKernelsError;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;
use mist_cuda_quantization_calibration_kernels::quantization_calibration_kernels_error::QuantizationCalibrationKernelsError;
use mist_cuda_quantized_activation_row_formats::quantized_activation_row_formats_error::QuantizedActivationRowFormatsError;
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;

use crate::cuda_kernel::CudaKernel;
use crate::kernel_buffer_argument::KernelBufferArgument;

#[derive(Debug, Error)]
pub enum CudaKernelsError {
    #[error("the counts of a round exceed the step capacity the launch list was validated at")]
    RoundCountsAboveStepCapacity(#[source] BatchDimensionExpressionsError),
    #[error(
        "a logit chunk of {row_count} rows exceeds the {chunk_row_capacity} rows the logits hold"
    )]
    LogitChunkRowsExceedChunkCapacity {
        row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error("the width of a logit row does not fit usize")]
    LogitRowWidthExceedsUsize(#[source] TryFromIntError),
    #[error("the rows a logit chunk holds do not fit usize")]
    LogitChunkRowCapacityExceedsUsize(#[source] TryFromIntError),
    #[error("a row count of highest logit rows does not fit usize")]
    HighestLogitRowCountExceedsUsize(#[source] TryFromIntError),
    #[error(
        "{row_count} highest logit rows from chunk row {first_chunk_row} exceed the {chunk_row_capacity} rows the logits hold"
    )]
    HighestLogitRowsExceedChunkCapacity {
        first_chunk_row: usize,
        row_count: NonZeroU32,
        chunk_row_capacity: NonZeroU32,
    },
    #[error("highest logit rows lie outside the logits of a chunk")]
    HighestLogitRowsOutsideLogitChunk(#[source] CudaDeviceRegionError),
    #[error("the input column count of the logits does not fit usize")]
    LogitInputColumnCountExceedsUsize(#[source] TryFromIntError),
    #[error("the rows of a logit chunk do not fit usize")]
    LogitChunkRowCountExceedsUsize(#[source] TryFromIntError),
    #[error("a logit chunk reads rows outside its input rows")]
    LogitChunkOutsideInputRows(#[source] CudaDeviceRegionError),
    #[error(
        "{kernel:?} reads whole k groups of {k_group_input_columns} input columns, which do not divide {input_column_count} input columns"
    )]
    Nvfp4MmaInputColumnsNotWholeKGroups {
        kernel: CudaKernel,
        input_column_count: u32,
        k_group_input_columns: u32,
    },
    #[error(
        "the expert kernels route {experts_per_token} of {expert_count} experts per token, but hold at most {max_experts_per_token} of {max_expert_count}"
    )]
    ExpertRoutingPastKernelLimits {
        expert_count: u32,
        experts_per_token: u32,
        max_expert_count: u32,
        max_experts_per_token: u32,
    },
    #[error("the primary context of the device cannot be made current")]
    ContextNotMadeCurrent(#[source] CudaDriverError),
    #[error(
        "a listed launch names geometry {geometry_index}, which the round's planned launches do not hold"
    )]
    LaunchGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error(
        "a listed embedding lookup names geometry {geometry_index}, which the round's planned embedding lookups do not hold"
    )]
    EmbeddingLookupGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("an embedding lookup is invalid at the step capacity")]
    EmbeddingLookupLaunchInvalidAtStepCapacity(#[source] EmbeddingLookupKernelsError),
    #[error(
        "a listed activation quantization names geometry {geometry_index}, which the round's planned activation quantizations do not hold"
    )]
    ActivationQuantizationGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error(
        "a listed gated delta rule launch names geometry {geometry_index}, which the round's planned gated delta rule launches do not hold"
    )]
    GatedDeltaRuleGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a gated delta rule launch is invalid at the step capacity")]
    GatedDeltaRuleLaunchInvalidAtStepCapacity(#[source] GatedDeltaRuleKernelsError),
    #[error("the delta-rule inputs of a launch list are invalid at the step capacity")]
    DeltaRuleInputsInvalidAtStepCapacity(#[source] GatedDeltaRuleKernelsError),
    #[error(
        "a listed paged attention launch names geometry {geometry_index}, which the round's planned paged attention launches do not hold"
    )]
    PagedAttentionGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a paged attention launch is invalid at the step capacity")]
    PagedAttentionLaunchInvalidAtStepCapacity(#[source] PagedAttentionKernelsError),
    #[error(
        "a listed quantization calibration launch names geometry {geometry_index}, which the round's planned quantization calibration launches do not hold"
    )]
    QuantizationCalibrationGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a quantization calibration launch is invalid at the step capacity")]
    QuantizationCalibrationLaunchInvalidAtStepCapacity(
        #[source] QuantizationCalibrationKernelsError,
    ),
    #[error(
        "a listed SwiGLU launch names geometry {geometry_index}, which the round's planned SwiGLU launches do not hold"
    )]
    SwigluGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a SwiGLU launch is invalid at the step capacity")]
    SwigluLaunchInvalidAtStepCapacity(#[source] SwigluKernelsError),
    #[error(
        "a listed normalization launch names geometry {geometry_index}, which the round's planned normalization launches do not hold"
    )]
    NormalizationGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a normalization launch is invalid at the step capacity")]
    NormalizationLaunchInvalidAtStepCapacity(#[source] NormalizationKernelsError),
    #[error("an activation quantization is invalid at the step capacity")]
    ActivationQuantizationLaunchInvalidAtStepCapacity(#[source] ActivationQuantizationKernelsError),
    #[error(
        "listed delta-rule input launches name geometry {geometry_index}, which the round's planned launches do not hold"
    )]
    DeltaRuleInputGeometryNotInRoundPlannedLaunches { geometry_index: usize },
    #[error("a buffer argument of a kernel launch cannot be used")]
    BufferArgumentRejected(#[source] KernelBufferArgumentCheckError<KernelBufferArgument>),
    #[error(
        "swiglu_and_quantize_nvfp4_grouped_rows loads whole vectors and stores whole code vectors, so {argument:?} must start, and its rows and first column must fall, on vector-load boundaries"
    )]
    SwigluAndQuantizeNvfp4GroupedRowsArgumentNotVectorAligned { argument: KernelBufferArgument },
    #[error(
        "an NVFP4 expert projection shares each accumulator scale among {output_columns_per_accumulator_scale} of its {output_column_count} output columns, which is not a whole number of tiles of {tile_column_count} columns dividing them"
    )]
    Nvfp4ExpertAccumulatorScaleColumnsNotWholeColumnTiles {
        output_columns_per_accumulator_scale: u32,
        output_column_count: u32,
        tile_column_count: u32,
    },
    #[error(
        "{kernel:?} needs {output_column_block_count} blocks of output columns, past the grid's y-dimension limit of {max_grid_block_count_y}"
    )]
    ProjectionOutputColumnBlocksPastGridLimit {
        kernel: CudaKernel,
        output_column_block_count: u32,
        max_grid_block_count_y: u32,
    },
    #[error(
        "the operands of {kernel:?} are not 16-byte aligned rows, which its tensor-core tiles stage"
    )]
    MmaOperandsNotVectorAligned { kernel: CudaKernel },
    #[error("quantized activation rows of a kernel launch cannot be used")]
    QuantizedActivationRowsRejected(
        #[source] QuantizedActivationRowFormatsError<KernelBufferArgument>,
    ),
    #[error("a tensor map of {byte_rows:?} cannot be encoded")]
    TensorMapNotEncoded {
        byte_rows: CudaTensorMapByteRows,
        source: CudaDriverError,
    },
    #[error("a tensor map region's byte count does not fit 64 bits")]
    TensorMapRegionByteCountExceedsU64(#[source] TryFromIntError),
    #[error(
        "the BF16 rows of a paired projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    PairedBf16RowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 rows of a linear projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    LinearRowsRowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 rows of a split-output projection of {input_column_count} columns do not fit 32 bits of bytes"
    )]
    SplitOutputLinearRowsRowBytesExceedU32 { input_column_count: NonZeroU32 },
    #[error(
        "the BF16 linear projection tiles staged by TMA were launched without their tensor maps"
    )]
    LinearRowsTensorMapsAbsent,
    #[error(
        "the BF16 split-output projection tiles staged by TMA were launched without their tensor maps"
    )]
    SplitOutputLinearRowsTensorMapsAbsent,
    #[error("the NVFP4 projection tiles staged by TMA were launched without their tensor maps")]
    Nvfp4LinearTensorMapsAbsent,
    #[error("the kernels cannot be loaded")]
    KernelsNotLoaded(#[source] LoadedCudaKernelFamilyError<CudaKernel>),
    #[error("the kernels cannot be unloaded")]
    KernelsNotUnloaded(#[source] LoadedCudaKernelFamilyError<CudaKernel>),
    #[error("the embedding lookup kernels cannot be loaded")]
    EmbeddingLookupKernelsNotLoaded(#[source] EmbeddingLookupKernelsError),
    #[error("the embedding lookup kernels cannot be unloaded")]
    EmbeddingLookupKernelsNotUnloaded(#[source] EmbeddingLookupKernelsError),
    #[error("the activation quantization kernels cannot be loaded")]
    ActivationQuantizationKernelsNotLoaded(#[source] ActivationQuantizationKernelsError),
    #[error("the activation quantization kernels cannot be unloaded")]
    ActivationQuantizationKernelsNotUnloaded(#[source] ActivationQuantizationKernelsError),
    #[error("the gated delta rule kernels cannot be loaded")]
    GatedDeltaRuleKernelsNotLoaded(#[source] GatedDeltaRuleKernelsError),
    #[error("the gated delta rule kernels cannot be unloaded")]
    GatedDeltaRuleKernelsNotUnloaded(#[source] GatedDeltaRuleKernelsError),
    #[error("the paged attention kernels cannot be loaded")]
    PagedAttentionKernelsNotLoaded(#[source] PagedAttentionKernelsError),
    #[error("the paged attention kernels cannot be unloaded")]
    PagedAttentionKernelsNotUnloaded(#[source] PagedAttentionKernelsError),
    #[error("the quantization calibration kernels cannot be loaded")]
    QuantizationCalibrationKernelsNotLoaded(#[source] QuantizationCalibrationKernelsError),
    #[error("the quantization calibration kernels cannot be unloaded")]
    QuantizationCalibrationKernelsNotUnloaded(#[source] QuantizationCalibrationKernelsError),
    #[error("the highest-logit rows of a logit chunk cannot be used")]
    HighestLogitRowsRejected(#[source] LogitArgmaxKernelsError),
    #[error("the logit argmax kernels cannot be loaded")]
    LogitArgmaxKernelsNotLoaded(#[source] LogitArgmaxKernelsError),
    #[error("the logit argmax kernels cannot be unloaded")]
    LogitArgmaxKernelsNotUnloaded(#[source] LogitArgmaxKernelsError),
    #[error("the SwiGLU kernels cannot be loaded")]
    SwigluKernelsNotLoaded(#[source] SwigluKernelsError),
    #[error("the SwiGLU kernels cannot be unloaded")]
    SwigluKernelsNotUnloaded(#[source] SwigluKernelsError),
    #[error("the normalization kernels cannot be loaded")]
    NormalizationKernelsNotLoaded(#[source] NormalizationKernelsError),
    #[error("the normalization kernels cannot be unloaded")]
    NormalizationKernelsNotUnloaded(#[source] NormalizationKernelsError),
    #[error("the queued kernels did not complete")]
    QueuedKernelsNotCompleted { source: CudaDriverError },
    #[error("{kernel:?} did not complete")]
    KernelNotCompleted {
        kernel: CudaKernel,
        source: CudaDriverError,
    },
    #[error("a kernel cannot be launched")]
    KernelNotLaunched(#[source] LoadedCudaKernelFamilyError<CudaKernel>),
    #[error("an embedding lookup kernel cannot be launched")]
    EmbeddingLookupKernelNotLaunched(#[source] EmbeddingLookupKernelsError),
    #[error("an activation quantization kernel cannot be launched")]
    ActivationQuantizationKernelNotLaunched(#[source] ActivationQuantizationKernelsError),
    #[error("a gated delta rule kernel cannot be launched")]
    GatedDeltaRuleKernelNotLaunched(#[source] GatedDeltaRuleKernelsError),
    #[error("a paged attention kernel cannot be launched")]
    PagedAttentionKernelNotLaunched(#[source] PagedAttentionKernelsError),
    #[error("a quantization calibration kernel cannot be launched")]
    QuantizationCalibrationKernelNotLaunched(#[source] QuantizationCalibrationKernelsError),
    #[error("a logit argmax kernel cannot be launched")]
    LogitArgmaxKernelNotLaunched(#[source] LogitArgmaxKernelsError),
    #[error("a SwiGLU kernel cannot be launched")]
    SwigluKernelNotLaunched(#[source] SwigluKernelsError),
    #[error("a normalization kernel cannot be launched")]
    NormalizationKernelNotLaunched(#[source] NormalizationKernelsError),
}
