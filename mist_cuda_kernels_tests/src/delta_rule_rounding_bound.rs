use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::rounding_error_bound::RoundingErrorBound;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaRuleRoundingBound {
    pub step_error_gamma: f64,
    pub output_error_gamma: f64,
}

impl DeltaRuleRoundingBound {
    /// # Errors
    ///
    /// Returns [`CudaKernelsTestsError::CaseKeyDimensionExceedsU32`] for a key dimension past `u32`, or [`CudaKernelsTestsError::CaseArithmeticOverflow`] when its rounded operation counts overflow.
    pub fn new(key_dimension: usize) -> Result<Self, CudaKernelsTestsError> {
        let key_dimension = u32::try_from(key_dimension)
            .map_err(CudaKernelsTestsError::CaseKeyDimensionExceedsU32)?;
        let gamma_of = |extra_operation_count: u32, gamma: fn(RoundingErrorBound) -> f64| {
            key_dimension
                .checked_add(extra_operation_count)
                .map(|rounded_operation_count| {
                    gamma(RoundingErrorBound {
                        rounded_operation_count,
                    })
                })
                .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)
        };
        let reference_gamma = key_dimension
            .checked_add(16)
            .and_then(|operations| operations.checked_add(key_dimension))
            .map(|rounded_operation_count| {
                RoundingErrorBound {
                    rounded_operation_count,
                }
                .f64_gamma()
            })
            .ok_or(CudaKernelsTestsError::CaseArithmeticOverflow)?;

        Ok(Self {
            step_error_gamma: gamma_of(5, RoundingErrorBound::f32_gamma)? + reference_gamma,
            output_error_gamma: gamma_of(0, RoundingErrorBound::f32_gamma)? + reference_gamma,
        })
    }
}
