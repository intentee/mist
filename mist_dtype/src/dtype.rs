use std::fmt::Debug;

use crate::safetensors_dtype::SafetensorsDtype;

pub trait Dtype: Debug + Sync {
    fn checked_storage_bytes(&self, element_count: u64) -> Option<u64>;

    fn decode_to_f32(&self, bytes: &[u8]) -> Option<Vec<f32>>;

    fn decode_to_f64(&self, bytes: &[u8]) -> Option<Vec<f64>> {
        self.decode_to_f32(bytes)
            .map(|values| values.into_iter().map(f64::from).collect())
    }

    fn encode_from_f32(&self, values: &[f32]) -> Vec<u8>;

    fn exact_bf16_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>>;

    fn exact_f32_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>>;

    fn safetensors_dtype(&self) -> SafetensorsDtype;
}
