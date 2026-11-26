use thiserror::Error;

#[derive(Clone, Debug, Error, Eq, PartialEq)]
pub enum CudaMemoryLayoutError {
    #[error("the byte count of the device arena overflows usize")]
    ArenaByteCountOverflow,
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
