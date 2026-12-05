use std::num::NonZeroU32;
use std::num::NonZeroU64;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_cuda_device_region::cuda_device_region_error::CudaDeviceRegionError;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

use crate::projection_input_quantization::ProjectionInputQuantization;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CudaMemoryLayoutError {
    #[error("the byte count of the device arena overflows usize")]
    ArenaByteCountOverflow,
    #[error("the step metadata regions span more bytes than u32 holds")]
    StepMetadataSpanByteCountExceedsU32,
    #[error("the offset of a step metadata region in its span does not fit usize")]
    StepMetadataRegionOffsetExceedsUsize,
    #[error("the bytes of one KV page do not fit usize")]
    BytesPerKvPageExceedsUsize(#[source] TryFromIntError),
    #[error("the KV cache elements of one KV page do not fit u32")]
    ElementsPerKvPageExceedsU32(#[source] TryFromIntError),
    #[error(
        "the architecture declares {} convolution states, but the CUDA kernels store them as {}",
        declared_dtype.tag(),
        kernel_dtype.tag()
    )]
    ConvolutionStateDtypeUnsupported {
        declared_dtype: SafetensorsDtype,
        kernel_dtype: SafetensorsDtype,
    },
    #[error(
        "the architecture declares {} delta-rule states, but the CUDA kernels store them as {}",
        declared_dtype.tag(),
        kernel_dtype.tag()
    )]
    DeltaRuleStateDtypeUnsupported {
        declared_dtype: SafetensorsDtype,
        kernel_dtype: SafetensorsDtype,
    },
    #[error(
        "the architecture declares a {} KV cache, but the CUDA kernels store keys and values only as BF16 or F8_E4M3",
        declared_dtype.tag()
    )]
    KvCacheDtypeUnsupported { declared_dtype: SafetensorsDtype },
    #[error(
        "the KV cache is F8_E4M3, but the attention layer of {key_projection_name} declares no key and value scale tensors"
    )]
    Fp8E4m3KvCacheWithoutScaleTensors { key_projection_name: String },
    #[error(
        "the KV cache is BF16, but an attention layer declares the KV cache scale tensor {key_scale_tensor_name}"
    )]
    KvCacheScaleTensorsForBf16KvCache { key_scale_tensor_name: String },
    #[error("the byte offset of KV page {kv_page} overflows usize")]
    KvPageByteOffsetOverflow { kv_page: u32 },
    #[error("the KV page index does not fit usize")]
    KvPageExceedsUsize(#[source] TryFromIntError),
    #[error("KV page {kv_page} lies past the {kv_page_count} pages of the pool")]
    KvPageOutsidePool {
        kv_page: u32,
        kv_page_count: NonZeroU32,
    },
    #[error("a KV page does not lie inside the region of the pool")]
    KvPageOutsidePoolRegion(#[source] CudaDeviceRegionError),
    #[error("a mixture of experts holds no expert, or more experts than fit in 32 bits")]
    ExpertCountNotNonZeroU32,
    #[error(
        "the shared expert projection {projection_name} is not NVFP4, so it cannot be computed among the NVFP4 experts"
    )]
    SharedExpertProjectionNotNvfp4 { projection_name: String },
    #[error(
        "the shared expert projection {projection_name} maps {input_width} to {output_width} columns, not the {expert_input_width} to {expert_output_width} of the experts it is computed among"
    )]
    SharedExpertShapeDiffersFromExperts {
        projection_name: String,
        input_width: u32,
        output_width: u32,
        expert_input_width: u32,
        expert_output_width: u32,
    },
    #[error(
        "the NVFP4 experts read {input_width} input columns, which are not whole blocks of {block_element_count}"
    )]
    Nvfp4ExpertInputNotWholeBlocks {
        input_width: u32,
        block_element_count: u32,
    },
    #[error(
        "the projections {projection_names:?} read one input but quantize it as {input_quantizations:?}"
    )]
    SharedInputFormatsDiffer {
        projection_names: Vec<String>,
        input_quantizations: Vec<ProjectionInputQuantization>,
    },
    #[error(
        "the NVFP4 projection {module_name} has {input_width} input columns, which are not whole blocks of {block_element_count}"
    )]
    Nvfp4ProjectionInputNotWholeBlocks {
        module_name: String,
        input_width: u32,
        block_element_count: u32,
    },
    #[error(
        "the query-key-value projection {projection_name} has {output_width} output rows, not the {query_key_value_width} its heads need"
    )]
    QueryKeyValueWidthMismatch {
        projection_name: String,
        output_width: u32,
        query_key_value_width: u32,
    },
    #[error(
        "the query projection {projection_name} has {output_width} output rows, not the {query_and_gate_width} its query and gate heads need"
    )]
    QueryAndGateWidthMismatch {
        projection_name: String,
        output_width: u32,
        query_and_gate_width: u64,
    },
    #[error(
        "the readout program takes final hidden states {program_input_width} wide, but the decoder's are {hidden_width} wide"
    )]
    ReadoutProgramInputWidthMismatch {
        program_input_width: NonZeroU32,
        hidden_width: NonZeroU32,
    },
    #[error(
        "a recurrent state fragment of {fragment_byte_count} B does not fit a KV page of {bytes_per_kv_page} B"
    )]
    RecurrentStateFragmentLargerThanKvPage {
        fragment_byte_count: u64,
        bytes_per_kv_page: NonZeroU64,
    },
    #[error("the offset of a recurrent state fragment in its KV page overflows")]
    RecurrentStateFragmentOffsetOverflow,
    #[error("the recurrent state fragments of one sequence cannot be numbered with u32")]
    RecurrentStateFragmentCountExceedsU32,
    #[error("the open-chunk rows of one delta rule head have more F32 elements than u32 counts")]
    OpenChunkRowsFragmentElementCountExceedsU32,
    #[error("the KV page ordinals of one recurrent state do not fit u32")]
    RecurrentStatePageOrdinalExceedsU32(#[source] TryFromIntError),
    #[error("a decoder without full attention layers has no KV pages to size the pool by")]
    DecoderWithoutFullAttentionLayers,
    #[error(
        "the external embedding rows hold {region_byte_count} bytes, not the {required_byte_count} of their rows"
    )]
    ActivationStoreByteCountMismatch {
        required_byte_count: usize,
        region_byte_count: usize,
    },
    #[error(
        "the single layer needs {single_layer_bytes_per_kv_page} bytes of every KV page, more than the model's {whole_model_bytes_per_kv_page}"
    )]
    SingleLayerKvSlicesExceedWholeModelKvPage {
        single_layer_bytes_per_kv_page: u64,
        whole_model_bytes_per_kv_page: NonZeroU64,
    },
    #[error(
        "the slice of every KV page that holds a layer's keys or values cannot be carved out of the KV page pool"
    )]
    LayerKeyOrValueSliceOfEveryKvPageNotCarved(#[source] CudaDeviceRegionError),
    #[error("logits are read out of a model that has no LM head")]
    LogitReadoutWithoutLmHead,
    #[error("the remainder of a region copied in fragments cannot be carved from its region")]
    RegionCopyRemainderNotCarved(#[source] CudaDeviceRegionError),
    #[error("a width of the decoder does not fit in 32 bits")]
    WidthOverflow,
    #[error("the rotary position embedding rotates no pair of head dimensions")]
    RotaryEmbeddingWithoutPairs,
}
