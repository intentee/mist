use std::fmt::Debug;

use crate::decoder_layout_and_tensor_schemas::DecoderLayoutAndTensorSchemas;

pub trait ModelArchitecture: Debug + Sync {
    fn checked_decoder_layout_and_tensor_schemas(&self) -> Option<DecoderLayoutAndTensorSchemas>;

    fn checked_kv_cache_bytes_per_token(&self) -> Option<u64>;

    fn checked_recurrent_state_bytes_per_sequence(&self) -> Option<u64>;
}
