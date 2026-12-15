use serde::Deserialize;
use serde::Serialize;

/// Contiguous periodic repetition detected over raw generated token IDs.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct PeriodicTokenCycle {
    /// Cycle period length in tokens (`P >= 1`).
    pub period_tokens: usize,
    /// Number of complete contiguous repetitions (`>= 2`).
    pub full_cycles: usize,
    /// Total contiguous token span matching the period (`>= 2 * period_tokens`).
    pub span_tokens: usize,
}

impl PeriodicTokenCycle {
    /// Returns whether `self` ranks ahead of `other` by `(full_cycles, span_tokens)`.
    #[must_use]
    pub const fn is_more_repeated_than(self, other: Self) -> bool {
        let Self {
            full_cycles: self_cycles,
            span_tokens: self_span,
            ..
        } = self;
        let Self {
            full_cycles: other_cycles,
            span_tokens: other_span,
            ..
        } = other;
        self_cycles > other_cycles || (self_cycles == other_cycles && self_span > other_span)
    }
}
