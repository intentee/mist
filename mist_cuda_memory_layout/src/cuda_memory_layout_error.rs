use thiserror::Error;

use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CudaMemoryLayoutError {
    #[error("the byte count of the device arena overflows usize")]
    ArenaByteCountOverflow,
    #[error(
        "the architecture declares {} convolution states, but the CUDA kernels store them as {}",
        declared_dtype.tag(),
        stored_dtype.tag()
    )]
    ConvolutionStateDtypeUnsupported {
        declared_dtype: SafetensorsDtype,
        stored_dtype: SafetensorsDtype,
    },
    #[error(
        "the architecture declares {} delta-rule states, but the CUDA kernels store them as {}",
        declared_dtype.tag(),
        stored_dtype.tag()
    )]
    DeltaRuleStateDtypeUnsupported {
        declared_dtype: SafetensorsDtype,
        stored_dtype: SafetensorsDtype,
    },
    #[error(
        "the architecture declares a {} KV cache, but the CUDA kernels store keys and values as {}",
        declared_dtype.tag(),
        stored_dtype.tag()
    )]
    KvCacheDtypeUnsupported {
        declared_dtype: SafetensorsDtype,
        stored_dtype: SafetensorsDtype,
    },
    #[error(
        "the query-key-value projection {tensor_name} has {output_width} output rows, not the {query_key_value_width} its heads need"
    )]
    QueryKeyValueWidthMismatch {
        tensor_name: String,
        output_width: u32,
        query_key_value_width: u64,
    },
    #[error(
        "the query projection {tensor_name} has {output_width} output rows, not the {query_and_gate_width} its query and gate heads need"
    )]
    QueryAndGateWidthMismatch {
        tensor_name: String,
        output_width: u32,
        query_and_gate_width: u64,
    },
    #[error("a width of the decoder does not fit in 32 bits")]
    WidthOverflow,
}
