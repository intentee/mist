use std::io;
use std::num::TryFromIntError;

use thiserror::Error;

use mist_decoder_layout_fixtures::decoder_layout_fixtures_error::DecoderLayoutFixturesError;
use mist_synthetic_safetensors_shard::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;

#[derive(Debug, Error)]
pub enum WrittenShardError {
    #[error("the shard contents cannot be generated")]
    ContentsNotGenerated(#[source] SyntheticSafetensorsShardError),
    #[error("the explicit tensor {name} is not in the shard")]
    ExplicitTensorNotInShard { name: String },
    #[error("the header entry of an explicit tensor cannot be parsed")]
    ExplicitTensorEntryNotParsable(#[source] serde_json::Error),
    #[error("the data offset of an explicit tensor does not fit in memory")]
    ExplicitTensorOffsetExceedsUsize(#[source] TryFromIntError),
    #[error("the shard contents cannot be encoded")]
    ContentsNotEncodable(#[source] SyntheticSafetensorsShardError),
    #[error("the shard cannot be written into a temporary directory")]
    ShardNotWritable(#[source] io::Error),
    #[error("the tiny synthetic decoder layout and tensor schemas cannot be derived")]
    TinyArchitectureNotDerivable(#[source] DecoderLayoutFixturesError),
}
