use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Bf16Rounding;

impl Bf16Rounding {
    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple`] when the values do not encode to whole BF16 values.
    pub fn rounded_values(values: &[f32]) -> Result<Vec<f64>, CudaKernelsTestsError> {
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(values))
            .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)
    }
}
