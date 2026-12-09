use std::num::TryFromIntError;

use thiserror::Error;

use mist_argmax_slice_reduction::highest_vocabulary_logit_row_error::HighestVocabularyLogitRowError;
use mist_cuda_activation_quantization_kernels::activation_quantization_kernels_error::ActivationQuantizationKernelsError;
use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_launch_list::launch_list_error::LaunchListError;
use mist_cuda_logit_argmax_kernels::logit_argmax_kernels_error::LogitArgmaxKernelsError;
use mist_cuda_normalization_kernels::normalization_kernels_error::NormalizationKernelsError;
use mist_cuda_paged_attention_kernels::paged_attention_kernels_error::PagedAttentionKernelsError;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;
use mist_cuda_swiglu_kernels::swiglu_kernels_error::SwigluKernelsError;
use mist_mma_reference::mma_reference_error::MmaReferenceError;
use mist_nvfp4_activation_quantization::nvfp4_token_quantization_error::Nvfp4TokenQuantizationError;
use mist_token_sampler::finite_logits_error::FiniteLogitsError;

#[derive(Debug, Error)]
pub enum KernelFamiliesTestsError {
    #[error("an activation quantization of a kernel case cannot be run")]
    ActivationQuantizationKernelNotRun(#[source] ActivationQuantizationKernelsError),
    #[error("the tensor-core emulation rejects the case operands")]
    TensorCoreEmulationRejected(#[source] MmaReferenceError),
    #[error("the input columns of an NVFP4 case are not whole NVFP4 blocks")]
    Nvfp4InputColumnsNotWholeBlocks,
    #[error("the NVFP4 token quantization emulation rejects the case rows")]
    Nvfp4TokenQuantizationRejected(#[source] Nvfp4TokenQuantizationError),
    #[error(
        "the NVFP4 case's {scale_count} accumulator scales of {output_columns_per_accumulator_scale} output columns each do not reach output column {output_column}"
    )]
    AccumulatorScaleMissingForOutputColumn {
        output_column: usize,
        scale_count: usize,
        output_columns_per_accumulator_scale: usize,
    },
    #[error("the highest vocabulary logits downloaded from the kernel cannot be decoded")]
    HighestLogitsNotDecodable(#[source] HighestVocabularyLogitRowError),
    #[error("the greedy sampler finds no highest logit in a row")]
    SamplerHighestLogitNotFound(#[source] FiniteLogitsError),
    #[error("arithmetic on the dimensions of a kernel case overflows")]
    CaseArithmeticOverflow,
    #[error("the bytes of a recurrent state fragment do not fit u64")]
    FragmentByteCountExceedsU64(#[source] TryFromIntError),
    #[error("the residue an element of a kernel case is generated from does not fit u16")]
    CaseElementResidueExceedsU16(#[source] TryFromIntError),
    #[error("the residue an FP8 weight code of a kernel case is generated from does not fit u8")]
    WeightCodeExceedsU8(#[source] TryFromIntError),
    #[error("the key dimension of the case does not fit u32")]
    CaseKeyDimensionExceedsU32(#[source] TryFromIntError),
    #[error("a case key does not fit 16 bits")]
    CaseKeyDimensionExceedsU16(#[source] TryFromIntError),
    #[error("the expert {expert} is outside the experts of the case")]
    ExpertOutsideTheCase { expert: u32 },
    #[error("the token {token} is outside the tokens of the case")]
    TokenOutsideTheCase { token: u32 },
    #[error("a mid-segment snapshot count does not fit 32 bits")]
    MidSegmentSnapshotCountExceedsU32(#[source] TryFromIntError),
    #[error("a dimension of a kernel case does not fit usize")]
    DimensionExceedsUsize(#[source] TryFromIntError),
    #[error(
        "an operand of a kernel case encodes to bytes that are not a whole number of BF16 values"
    )]
    EncodedOperandByteCountNotDtypeMultiple,
    #[error("the element count of a kernel case is zero or does not fit u32")]
    ElementCountNotNonZeroU32,
    #[error("device memory for a kernel case cannot be allocated")]
    DeviceMemoryNotAllocated(#[source] CudaDriverError),
    #[error("device memory of a kernel case cannot be read")]
    DeviceMemoryNotRead(#[source] CudaDriverError),
    #[error("device memory of a kernel case cannot be written")]
    DeviceMemoryNotWritten(#[source] CudaDriverError),
    #[error("the launch list of a kernel case cannot be run")]
    LaunchListNotRun(#[source] LaunchListError),
    #[error("a routed-experts launch of a kernel case cannot be run")]
    RoutedExpertsKernelNotRun(#[source] RoutedExpertsKernelsError),
    #[error("a dense projection launch of a kernel case cannot be run")]
    DenseProjectionKernelNotRun(#[source] DenseProjectionKernelsError),
    #[error("a gated delta rule launch of a kernel case cannot be run")]
    GatedDeltaRuleKernelNotRun(#[source] GatedDeltaRuleKernelsError),
    #[error("a paged attention launch of a kernel case cannot be run")]
    PagedAttentionKernelNotRun(#[source] PagedAttentionKernelsError),
    #[error("a logit argmax of a kernel case cannot be run")]
    LogitArgmaxKernelNotRun(#[source] LogitArgmaxKernelsError),
    #[error("a SwiGLU of a kernel case cannot be run")]
    SwigluKernelNotRun(#[source] SwigluKernelsError),
    #[error("a normalization of a kernel case cannot be run")]
    NormalizationKernelNotRun(#[source] NormalizationKernelsError),
    #[error("the query tile count of an attention case is zero or does not fit u32")]
    QueryTileCountNotNonZeroU32,
    #[error("the rotated pairs of a kernel case double past u32")]
    RotatedDimensionCountOverflow,
    #[error("the token count of a kernel case is zero or does not fit u32")]
    TokenCountNotNonZeroU32,
    #[error(
        "a token gate case holds {decay_token_count} tokens of decay inputs but {beta_token_count} tokens of beta inputs"
    )]
    TokenGateInputTokenCountsDiffer {
        decay_token_count: usize,
        beta_token_count: usize,
    },
    #[error(
        "a token gate case holds {input_count} inputs of one kind, which are not whole tokens of {value_head_count} value heads"
    )]
    TokenGateInputsNotWholeTokens {
        input_count: usize,
        value_head_count: u32,
    },
    #[error("an operand of a kernel case has no elements for token {token_index}")]
    TokenOperandMissing { token_index: usize },
    #[error("the page table of a kernel case has no entry {entry}")]
    PageTableEntryMissing { entry: usize },
    #[error("the slots of a kernel case have no head {slot_head}")]
    SlotHeadMissing { slot_head: usize },
    #[error("the output of a kernel case needs a byte count that overflows usize")]
    OutputByteCountOverflow,
    #[error("the byte count of a case's output segment does not fit u64")]
    OutputSegmentByteCountExceedsU64(#[source] TryFromIntError),
    #[error(
        "a segmented projection case lists {segment_count} output segments; the kernels take two or four"
    )]
    OutputSegmentCountUnsupported { segment_count: usize },
    #[error("the NVFP4 weight of a case cannot be decompressed")]
    Nvfp4WeightNotDecompressed,
    #[error(
        "the bytes downloaded from a kernel case are not a whole number of values of its dtype"
    )]
    DownloadedByteCountNotDtypeMultiple,
}
