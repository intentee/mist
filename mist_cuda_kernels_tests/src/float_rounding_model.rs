use crate::rounding_error_bound::RoundingErrorBound;
use crate::split_bf16_mma_dot_rounding::SplitBf16MmaDotRounding;
use crate::value_with_error_bound::ValueWithErrorBound;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatRoundingModel {
    pub unit_roundoff: f64,
    pub underflow_absolute_error: f64,
    pub exponential_relative_error: f64,
    pub exponential_underflow_absolute_error: f64,
}

impl FloatRoundingModel {
    #[must_use]
    pub fn cuda_f32() -> Self {
        let cuda_expf_maximum_ulp_error = 2.0;
        let f32_ulp_of_one = 2.0_f64.powi(-23);
        let smallest_f32_subnormal = 2.0_f64.powi(-149);

        Self {
            unit_roundoff: 2.0_f64.powi(-24),
            underflow_absolute_error: smallest_f32_subnormal / 2.0,
            exponential_relative_error: cuda_expf_maximum_ulp_error * f32_ulp_of_one,
            exponential_underflow_absolute_error: cuda_expf_maximum_ulp_error
                * smallest_f32_subnormal,
        }
    }

    #[must_use]
    pub fn host_f64() -> Self {
        let libm_exp_maximum_ulp_error = 1.0;
        let f64_ulp_of_one = 2.0_f64.powi(-52);
        let smallest_f64_subnormal = 2.0_f64.powi(-1074);

        Self {
            unit_roundoff: 2.0_f64.powi(-53),
            underflow_absolute_error: smallest_f64_subnormal / 2.0,
            exponential_relative_error: libm_exp_maximum_ulp_error * f64_ulp_of_one,
            exponential_underflow_absolute_error: libm_exp_maximum_ulp_error
                * smallest_f64_subnormal,
        }
    }

    #[must_use]
    pub fn difference(
        self,
        ValueWithErrorBound {
            value: left_value,
            error_bound: left_error_bound,
        }: ValueWithErrorBound,
        ValueWithErrorBound {
            value: right_value,
            error_bound: right_error_bound,
        }: ValueWithErrorBound,
    ) -> ValueWithErrorBound {
        self.rounded(
            left_value - right_value,
            left_error_bound + right_error_bound,
        )
    }

    #[must_use]
    pub fn dot(
        self,
        left: &[ValueWithErrorBound],
        right: &[ValueWithErrorBound],
        rounded_operation_count: u32,
    ) -> ValueWithErrorBound {
        let count = f64::from(rounded_operation_count);
        let gamma = count * self.unit_roundoff / count.mul_add(-self.unit_roundoff, 1.0);
        let [value, propagated_error, sum_of_magnitude_products] = left.iter().zip(right).fold(
            [0.0; 3],
            |[value, propagated_error, sum_of_magnitude_products], (left, right)| {
                [
                    left.value.mul_add(right.value, value),
                    left.magnitude_bound().mul_add(
                        right.error_bound,
                        right
                            .magnitude_bound()
                            .mul_add(left.error_bound, propagated_error),
                    ),
                    left.magnitude_bound()
                        .mul_add(right.magnitude_bound(), sum_of_magnitude_products),
                ]
            },
        );

        ValueWithErrorBound {
            value,
            error_bound: count.mul_add(
                self.underflow_absolute_error,
                gamma.mul_add(sum_of_magnitude_products, propagated_error),
            ),
        }
    }

    #[must_use]
    pub fn exponential(
        self,
        ValueWithErrorBound { value, error_bound }: ValueWithErrorBound,
    ) -> ValueWithErrorBound {
        let upper_value = 2.0_f64.mul_add(error_bound, value).exp();

        ValueWithErrorBound {
            value: value.exp(),
            error_bound: upper_value.mul_add(
                error_bound + self.exponential_relative_error,
                self.exponential_underflow_absolute_error,
            ),
        }
    }

    #[must_use]
    pub fn fused_multiply_add(
        self,
        left: ValueWithErrorBound,
        right: ValueWithErrorBound,
        ValueWithErrorBound {
            value: addend_value,
            error_bound: addend_error_bound,
        }: ValueWithErrorBound,
    ) -> ValueWithErrorBound {
        self.rounded(
            left.value.mul_add(right.value, addend_value),
            left.magnitude_bound().mul_add(
                right.error_bound,
                right
                    .magnitude_bound()
                    .mul_add(left.error_bound, addend_error_bound),
            ),
        )
    }

    #[must_use]
    pub fn product(
        self,
        left: ValueWithErrorBound,
        right: ValueWithErrorBound,
    ) -> ValueWithErrorBound {
        self.rounded(
            left.value * right.value,
            left.magnitude_bound().mul_add(
                right.error_bound,
                right.magnitude_bound() * left.error_bound,
            ),
        )
    }

    /// c + Σ lᵢrᵢ by chained BF16 tensor-core instructions on operands split into high and low BF16 parts. A split operand misses at
    /// most bf16's unit roundoff squared of its magnitude, as does the low × low product dropped when both are split; an instruction
    /// truncates its 16 products and its accumulator below 2^(emax − 25) and rounds toward zero (MMA-Sim, Microsoft Research,
    /// arXiv 2511.10909, as `mist_mma_reference::constants::FUSED_SUM_FRACTION_BITS`), at most 17 + 2 unit roundoffs of F32 of the
    /// magnitudes it sums; an F32 addition of two chains at most 2.
    #[must_use]
    pub fn split_bf16_mma_dot(
        self,
        accumulator: ValueWithErrorBound,
        left: &[ValueWithErrorBound],
        right: &[ValueWithErrorBound],
        SplitBf16MmaDotRounding {
            split_operands,
            chained_instructions,
            chain_additions,
        }: SplitBf16MmaDotRounding,
    ) -> ValueWithErrorBound {
        let instruction_terms: f64 = 17.0;
        let split_error = RoundingErrorBound::bf16_unit_roundoff().powi(2);
        let dropped_low_products = if split_operands > 1 { 1.0 } else { 0.0 };
        let relative_error = split_error.mul_add(
            f64::from(split_operands) + dropped_low_products,
            self.unit_roundoff
                * (instruction_terms + 2.0).mul_add(
                    f64::from(chained_instructions),
                    2.0 * f64::from(chain_additions),
                ),
        );
        let [value, propagated_error, sum_of_magnitudes] = left.iter().zip(right).fold(
            [
                accumulator.value,
                accumulator.error_bound,
                accumulator.magnitude_bound(),
            ],
            |[value, propagated_error, sum_of_magnitudes], (left, right)| {
                [
                    left.value.mul_add(right.value, value),
                    left.magnitude_bound().mul_add(
                        right.error_bound,
                        right
                            .magnitude_bound()
                            .mul_add(left.error_bound, propagated_error),
                    ),
                    left.magnitude_bound()
                        .mul_add(right.magnitude_bound(), sum_of_magnitudes),
                ]
            },
        );

        ValueWithErrorBound {
            value,
            error_bound: f64::from(chained_instructions.saturating_add(chain_additions)).mul_add(
                self.underflow_absolute_error,
                relative_error.mul_add(sum_of_magnitudes, propagated_error),
            ),
        }
    }

    #[must_use]
    pub fn sum(
        self,
        ValueWithErrorBound {
            value: left_value,
            error_bound: left_error_bound,
        }: ValueWithErrorBound,
        ValueWithErrorBound {
            value: right_value,
            error_bound: right_error_bound,
        }: ValueWithErrorBound,
    ) -> ValueWithErrorBound {
        self.rounded(
            left_value + right_value,
            left_error_bound + right_error_bound,
        )
    }

    fn rounded(self, value: f64, propagated_error: f64) -> ValueWithErrorBound {
        ValueWithErrorBound {
            value,
            error_bound: self.unit_roundoff.mul_add(
                2.0_f64.mul_add(propagated_error, value.abs()),
                propagated_error + self.underflow_absolute_error,
            ),
        }
    }
}
