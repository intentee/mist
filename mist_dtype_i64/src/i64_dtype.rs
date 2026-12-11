use mist_dtype::dtype::Dtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct I64Dtype;

impl I64Dtype {
    /// Decodes little-endian signed 64-bit integers without floating-point rounding.
    #[must_use]
    pub fn decode_le_i64(bytes: &[u8]) -> Option<Vec<i64>> {
        let (chunks, remainder) = bytes.as_chunks::<8>();

        remainder
            .is_empty()
            .then(|| chunks.iter().copied().map(i64::from_le_bytes).collect())
    }

    /// Encodes signed 64-bit integers into little-endian bytes.
    #[must_use]
    pub fn encode_le_i64(values: &[i64]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}

impl Dtype for I64Dtype {
    fn checked_storage_bytes(&self, element_count: u64) -> Option<u64> {
        element_count.checked_mul(size_of::<i64>() as u64)
    }

    fn decode_to_f32(&self, _bytes: &[u8]) -> Option<Vec<f32>> {
        None
    }

    fn encode_from_f32(&self, _values: &[f32]) -> Vec<u8> {
        Vec::new()
    }

    fn exact_bf16_bytes(&self, _bytes: Vec<u8>) -> Option<Vec<u8>> {
        None
    }

    fn exact_f32_bytes(&self, _bytes: Vec<u8>) -> Option<Vec<u8>> {
        None
    }

    fn safetensors_dtype(&self) -> SafetensorsDtype {
        SafetensorsDtype::I64
    }
}

#[cfg(test)]
mod tests {
    use mist_dtype::dtype::Dtype;
    use mist_dtype::safetensors_dtype::SafetensorsDtype;

    use super::I64Dtype;

    #[test]
    fn i64_bytes_roundtrip_and_report_storage_size() {
        let values = [0_i64, -7, 23_703_573_157_769];
        let encoded = I64Dtype::encode_le_i64(&values);

        assert_eq!(I64Dtype::decode_le_i64(&encoded), Some(values.to_vec()));
        assert_eq!(I64Dtype::decode_le_i64(&[1, 2, 3]), None);
        assert_eq!(I64Dtype.checked_storage_bytes(3), Some(24));
        assert_eq!(I64Dtype.checked_storage_bytes(u64::MAX), None);
        assert_eq!(I64Dtype.safetensors_dtype(), SafetensorsDtype::I64);
        assert_eq!(I64Dtype.safetensors_dtype().tag(), "I64");
        assert_eq!(I64Dtype.decode_to_f32(&encoded), None);
        assert_eq!(I64Dtype.encode_from_f32(&[1.0]), Vec::<u8>::new());
        assert_eq!(I64Dtype.exact_bf16_bytes(Vec::new()), None);
        assert_eq!(I64Dtype.exact_f32_bytes(Vec::new()), None);
    }
}
