use mist_dtype::decode_fixed_width_elements::decode_fixed_width_elements;
use mist_dtype::dtype::Dtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16Dtype;

impl Dtype for Bf16Dtype {
    fn checked_storage_bytes(&self, element_count: u64) -> Option<u64> {
        element_count.checked_mul(u64::from(u16::BITS / u8::BITS))
    }

    fn decode_to_f32(&self, bytes: &[u8]) -> Option<Vec<f32>> {
        decode_fixed_width_elements(bytes, |element| {
            f32::from_bits(u32::from(u16::from_le_bytes(element)) << 16)
        })
    }

    fn encode_from_f32(&self, values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| {
                let bits = value.to_bits();
                let rounding = 0x7fff_u32.wrapping_add((bits >> 16) & 1);
                let [_, _, low, high] = bits.wrapping_add(rounding).to_le_bytes();

                [low, high]
            })
            .collect()
    }

    fn exact_bf16_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        let whole_elements = bytes.as_chunks::<2>().1.is_empty();

        whole_elements.then_some(bytes)
    }

    fn exact_f32_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        let (elements, remainder) = bytes.as_chunks::<2>();

        remainder.is_empty().then(|| {
            elements
                .iter()
                .flat_map(|&[low, high]| [0, 0, low, high])
                .collect()
        })
    }

    fn safetensors_dtype(&self) -> SafetensorsDtype {
        SafetensorsDtype::Bf16
    }
}

#[cfg(test)]
mod tests {
    use mist_dtype::dtype::Dtype;

    use super::Bf16Dtype;

    #[test]
    fn encoding_rounds_to_nearest_ties_to_even() {
        assert_eq!(
            Bf16Dtype
                .decode_to_f64(&Bf16Dtype.encode_from_f32(&[1.0, 1.003_906_3, 1.011_718_8, -2.5]))
                .unwrap(),
            [1.0, 1.0, 1.015_625, -2.5]
        );
    }

    #[test]
    fn bfloat16_bytes_are_their_own_exact_bfloat16_bytes() {
        assert_eq!(
            Bf16Dtype.exact_bf16_bytes(vec![1, 2, 3, 4]),
            Some(vec![1, 2, 3, 4])
        );
    }

    #[test]
    fn bfloat16_bytes_widen_exactly_to_float32_bytes() {
        assert_eq!(
            Bf16Dtype.exact_f32_bytes(vec![0x80, 0x3f, 0x20, 0xc0]),
            Some(vec![0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0])
        );
    }

    #[test]
    fn odd_byte_count_has_no_exact_bfloat16_bytes() {
        assert_eq!(Bf16Dtype.exact_bf16_bytes(vec![1, 2, 3]), None);
    }

    #[test]
    fn odd_byte_count_is_not_bfloat16() {
        assert_eq!(Bf16Dtype.decode_to_f64(&[0, 0, 0]), None);
    }
}
