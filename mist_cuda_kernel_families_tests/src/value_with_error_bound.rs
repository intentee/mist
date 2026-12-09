#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ValueWithErrorBound {
    pub value: f64,
    pub error_bound: f64,
}

impl ValueWithErrorBound {
    #[must_use]
    pub const fn exact(value: f64) -> Self {
        Self {
            value,
            error_bound: 0.0,
        }
    }

    #[must_use]
    pub const fn negated(self) -> Self {
        Self {
            value: -self.value,
            error_bound: self.error_bound,
        }
    }

    #[must_use]
    pub const fn magnitude_bound(self) -> f64 {
        2.0_f64.mul_add(self.error_bound, self.value.abs())
    }
}
