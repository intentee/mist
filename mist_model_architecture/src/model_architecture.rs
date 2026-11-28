use std::fmt::Debug;

use mist_decoder_layout::decoder_layout::DecoderLayout;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;

pub trait ModelArchitecture: CheckpointTensorSchemas + Debug + Sync {
    fn checked_decoder_layout(&self) -> Option<DecoderLayout>;

    fn checked_kv_cache_bytes_per_token(&self) -> Option<u64>;

    fn checked_recurrent_state_bytes_per_sequence(&self) -> Option<u64>;
}
