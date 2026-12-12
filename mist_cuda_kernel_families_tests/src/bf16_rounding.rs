use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16Rounding;

impl Bf16Rounding {
    #[must_use]
    pub fn deterministic_bytes(count: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let values: Vec<f32> = (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bytes = state.to_le_bytes();
                let sample = i16::from_le_bytes([bytes[6], bytes[7]]);
                f32::from(sample) / 65_536.0_f32
            })
            .collect();
        Bf16Dtype.encode_from_f32(&values)
    }

    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple`] when the values do not encode to whole BF16 values.
    pub fn rounded_values(values: &[f32]) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(values))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }
}
