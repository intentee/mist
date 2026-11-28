use mist_dtype::decode_fixed_width_elements::decode_fixed_width_elements;
use mist_dtype::dtype::Dtype;
use mist_dtype::safetensors_dtype::SafetensorsDtype;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct U8Dtype;

impl Dtype for U8Dtype {
    fn checked_storage_bytes(&self, element_count: u64) -> Option<u64> {
        Some(element_count)
    }

    fn decode_to_f32(&self, bytes: &[u8]) -> Option<Vec<f32>> {
        decode_fixed_width_elements(bytes, |[byte]: [u8; 1]| f32::from(byte))
    }

    fn encode_from_f32(&self, values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .map(|&value| {
                (u8::MIN..=u8::MAX).fold(u8::MIN, |nearest, candidate| {
                    if (f32::from(candidate) - value).abs() < (f32::from(nearest) - value).abs() {
                        candidate
                    } else {
                        nearest
                    }
                })
            })
            .collect()
    }

    fn exact_bf16_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        Some(
            bytes
                .into_iter()
                .flat_map(|byte| {
                    let [_, _, low, high] = f32::from(byte).to_bits().to_le_bytes();

                    [low, high]
                })
                .collect(),
        )
    }

    fn exact_f32_bytes(&self, bytes: Vec<u8>) -> Option<Vec<u8>> {
        Some(
            bytes
                .into_iter()
                .flat_map(|byte| f32::from(byte).to_le_bytes())
                .collect(),
        )
    }

    fn safetensors_dtype(&self) -> SafetensorsDtype {
        SafetensorsDtype::U8
    }
}

#[cfg(test)]
mod tests {
    use mist_dtype::dtype::Dtype;

    use super::U8Dtype;

    #[test]
    fn bytes_decode_to_their_integer_values() {
        assert_eq!(
            U8Dtype.decode_to_f64(&[0, 7, 255]).unwrap(),
            [0.0, 7.0, 255.0]
        );
    }

    #[test]
    fn values_encode_to_their_nearest_byte() {
        assert_eq!(U8Dtype.encode_from_f32(&[0.0, 6.6, 255.0]), [0, 7, 255]);
    }

    #[test]
    fn bytes_widen_exactly_to_bfloat16_and_float32() {
        assert_eq!(
            [
                U8Dtype.exact_bf16_bytes(vec![1]),
                U8Dtype.exact_f32_bytes(vec![1])
            ],
            [Some(vec![0x80, 0x3f]), Some(vec![0, 0, 0x80, 0x3f])]
        );
    }
}
