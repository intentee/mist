use mist_dtype::decode_fixed_width_elements::decode_fixed_width_elements;
use mist_dtype::dtype::Dtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct F32Dtype;

impl Dtype for F32Dtype {
    fn checked_storage_bytes(&self, element_count: u64) -> Option<u64> {
        element_count.checked_mul(u64::from(u32::BITS / u8::BITS))
    }

    fn decode_to_f32(&self, bytes: &[u8]) -> Option<Vec<f32>> {
        decode_fixed_width_elements(bytes, f32::from_le_bytes)
    }

    fn encode_from_f32(&self, values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }

    fn exact_bf16_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        let (elements, remainder) = bytes.as_chunks::<4>();

        (remainder.is_empty()
            && elements
                .iter()
                .all(|&[lowest, low, _, _]| lowest == 0 && low == 0))
        .then(|| {
            elements
                .iter()
                .flat_map(|&[_, _, high, highest]| [high, highest])
                .collect()
        })
    }

    fn exact_f32_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        let whole_elements = bytes.as_chunks::<4>().1.is_empty();

        whole_elements.then_some(bytes)
    }

    fn safetensors_dtype(&self) -> SafetensorsDtype {
        SafetensorsDtype::F32
    }
}

#[cfg(test)]
mod tests {
    use mist_dtype::dtype::Dtype;

    use super::F32Dtype;

    #[test]
    fn little_endian_bytes_decode_to_their_value() {
        assert_eq!(
            F32Dtype
                .decode_to_f64(&F32Dtype.encode_from_f32(&[0.1, -3.5]))
                .unwrap(),
            [f64::from(0.1_f32), -3.5]
        );
    }

    #[test]
    fn values_without_low_bits_have_exact_bfloat16_bytes() {
        assert_eq!(
            F32Dtype.exact_bf16_bytes(F32Dtype.encode_from_f32(&[1.0, -2.5])),
            Some(vec![0x80, 0x3f, 0x20, 0xc0])
        );
    }

    #[test]
    fn value_with_low_bits_has_no_exact_bfloat16_bytes() {
        assert_eq!(
            F32Dtype.exact_bf16_bytes(F32Dtype.encode_from_f32(&[0.1])),
            None
        );
    }

    #[test]
    fn float32_bytes_are_their_own_exact_float32_bytes() {
        assert_eq!(
            F32Dtype.exact_f32_bytes(vec![1, 2, 3, 4]),
            Some(vec![1, 2, 3, 4])
        );
    }

    #[test]
    fn byte_count_not_a_multiple_of_four_is_not_f32() {
        assert_eq!(F32Dtype.decode_to_f64(&[0, 0, 0, 0, 0]), None);
    }
}
