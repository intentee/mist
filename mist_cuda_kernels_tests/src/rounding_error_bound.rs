#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoundingErrorBound {
    pub rounded_operation_count: u32,
}

impl RoundingErrorBound {
    #[must_use]
    pub fn bf16_dot_product_absolute_tolerance(
        self,
        reference_value: f64,
        sum_of_absolute_products: f64,
    ) -> f64 {
        let bf16_unit_roundoff = Self::bf16_unit_roundoff();

        bf16_unit_roundoff.mul_add(
            reference_value.abs(),
            (1.0 + bf16_unit_roundoff)
                * self.f32_dot_product_absolute_tolerance(sum_of_absolute_products),
        )
    }

    #[must_use]
    pub fn bf16_result_relative_tolerance(self) -> f64 {
        let bf16_unit_roundoff = Self::bf16_unit_roundoff();
        let f32_gamma = self.f32_gamma();
        let f64_gamma = self.f64_gamma();

        (f32_gamma.mul_add(bf16_unit_roundoff, f32_gamma + bf16_unit_roundoff) + f64_gamma)
            / (1.0 - f64_gamma)
    }

    #[must_use]
    pub fn bf16_unit_roundoff() -> f64 {
        2.0_f64.powi(-8)
    }

    #[must_use]
    pub fn bf16_weighted_average_absolute_tolerance(
        self,
        reference_value: f64,
        sum_of_absolute_weighted_values: f64,
    ) -> f64 {
        let bf16_unit_roundoff = Self::bf16_unit_roundoff();
        let f64_gamma = self.f64_gamma();
        let f32_gamma = self.f32_gamma();
        let term_perturbation =
            bf16_unit_roundoff.mul_add(f32_gamma, bf16_unit_roundoff + f32_gamma);
        let average_error = 2.0 * term_perturbation / (1.0 - term_perturbation);

        bf16_unit_roundoff.mul_add(
            reference_value.abs(),
            (1.0 + bf16_unit_roundoff)
                * (average_error + f64_gamma)
                * sum_of_absolute_weighted_values
                / (1.0 - f64_gamma),
        )
    }

    #[must_use]
    pub fn f32_dot_product_absolute_tolerance(self, sum_of_absolute_products: f64) -> f64 {
        let f64_gamma = self.f64_gamma();

        (self.f32_gamma() + f64_gamma) * sum_of_absolute_products / (1.0 - f64_gamma)
    }

    #[must_use]
    pub fn f32_gamma(self) -> f64 {
        self.gamma(Self::f32_unit_roundoff())
    }

    #[must_use]
    pub fn f32_result_of_f64_evaluations_absolute_tolerance(
        self,
        reference_value: f64,
        magnitude: f64,
    ) -> f64 {
        let f32_unit_roundoff = Self::f32_unit_roundoff();

        f32_unit_roundoff.mul_add(
            reference_value.abs(),
            (1.0 + f32_unit_roundoff) * self.f64_gamma() * magnitude,
        )
    }

    #[must_use]
    pub fn f32_unit_roundoff() -> f64 {
        f64::from(f32::EPSILON) / 2.0
    }

    #[must_use]
    pub fn f64_gamma(self) -> f64 {
        self.gamma(f64::EPSILON / 2.0)
    }

    fn gamma(self, unit_roundoff: f64) -> f64 {
        let rounding_error = f64::from(self.rounded_operation_count) * unit_roundoff;

        rounding_error / (1.0 - rounding_error)
    }
}

#[cfg(test)]
mod tests {
    use super::RoundingErrorBound;

    #[test]
    fn bound_without_roundings_is_the_bf16_unit_roundoff() {
        assert_eq!(
            RoundingErrorBound {
                rounded_operation_count: 0
            }
            .bf16_result_relative_tolerance(),
            2.0_f64.powi(-8)
        );
    }
}
