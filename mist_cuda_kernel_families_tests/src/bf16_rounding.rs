use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16Rounding;

impl Bf16Rounding {
    /// # Errors
    ///
    /// Returns [`KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple`] when the values do not encode to whole BF16 values.
    pub fn rounded_values(values: &[f32]) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(values))
            .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }
}
