use std::num::NonZeroU32;

/// Validated, total-equality Top-K / Top-P sampling parameters shared across CPU and GPU samplers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TopKTopPSpec {
    temperature_bits: u64,
    top_k: NonZeroU32,
    top_p_bits: u64,
    seed: u64,
}

impl TopKTopPSpec {
    #[must_use]
    pub fn new(temperature: f64, top_k: NonZeroU32, top_p: f64, seed: u64) -> Option<Self> {
        (temperature.is_finite() && temperature > 0.0 && top_p > 0.0 && top_p <= 1.0).then(|| {
            Self {
                temperature_bits: temperature.to_bits(),
                top_k,
                top_p_bits: top_p.to_bits(),
                seed,
            }
        })
    }

    #[must_use]
    pub const fn seed(self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn temperature(self) -> f64 {
        f64::from_bits(self.temperature_bits)
    }

    #[must_use]
    pub const fn top_k(self) -> NonZeroU32 {
        self.top_k
    }

    #[must_use]
    pub const fn top_p(self) -> f64 {
        f64::from_bits(self.top_p_bits)
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use super::TopKTopPSpec;

    #[test]
    fn valid_parameters_round_trip_and_invalid_parameters_are_rejected() {
        let top_k = NonZeroU32::new(40).unwrap();
        let spec = TopKTopPSpec::new(0.7, top_k, 0.9, 123).unwrap();
        assert_eq!(spec.temperature().to_bits(), 0.7_f64.to_bits());
        assert_eq!(spec.top_k(), top_k);
        assert_eq!(spec.top_p().to_bits(), 0.9_f64.to_bits());
        assert_eq!(spec.seed(), 123);
        assert_eq!(spec, TopKTopPSpec::new(0.7, top_k, 0.9, 123).unwrap());

        assert!(TopKTopPSpec::new(0.0, top_k, 0.9, 1).is_none());
        assert!(TopKTopPSpec::new(f64::NAN, top_k, 0.9, 1).is_none());
        assert!(TopKTopPSpec::new(0.7, top_k, 0.0, 1).is_none());
        assert!(TopKTopPSpec::new(0.7, top_k, 1.1, 1).is_none());
    }
}
