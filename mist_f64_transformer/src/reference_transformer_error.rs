use std::num::TryFromIntError;

use thiserror::Error;

use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint_tests::written_shard_error::WrittenShardError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum ReferenceTransformerError {
    #[error("a dimension of the decoder layout does not fit in memory")]
    DimensionExceedsUsize(#[source] TryFromIntError),
    #[error("the query-key width of a gated delta net does not fit in 32 bits")]
    QueryKeyWidthOverflow,
    #[error("the decoder layout has no LM head to compute logits with")]
    LmHeadNotInModel,
    #[error("the checkpoint cannot be loaded")]
    CheckpointNotLoadable(#[source] SafetensorsCheckpointError),
    #[error("the synthetic shard contents cannot be generated")]
    SyntheticShardNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the synthetic shard cannot be written")]
    SyntheticShardNotWritten(#[source] WrittenShardError),
    #[error(
        "the projection {module_name} quantizes its activations to FP8 E4M3 per token, which the reference transformer does not emulate"
    )]
    Fp8E4m3ActivationQuantizationUnsupported { module_name: String },
    #[error(
        "the projection {module_name} quantizes its activations to NVFP4 blocks, which the reference transformer does not emulate"
    )]
    Nvfp4ActivationQuantizationUnsupported { module_name: String },
    #[error(
        "the experts routed by {router_tensor_name} quantize their activations to NVFP4 blocks, which the reference transformer does not emulate"
    )]
    Nvfp4ExpertActivationQuantizationUnsupported { router_tensor_name: String },
    #[error("the bytes of the tensor {name} are not whole values of its dtype")]
    TensorBytesNotDecodable { name: String },
    #[error("the tensor {name} is missing from the loaded checkpoint")]
    TensorMissing { name: String },
    #[error("the token id {token_id} does not fit in a memory-sized index")]
    TokenIdExceedsUsize {
        token_id: u32,
        #[source]
        source: TryFromIntError,
    },
    #[error("the token id {token_id} is outside the {embedding_row_count} embedding rows")]
    TokenIdOutsideEmbedding {
        token_id: u32,
        embedding_row_count: usize,
    },
}
