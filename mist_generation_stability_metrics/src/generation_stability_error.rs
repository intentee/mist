use thiserror::Error;

/// Error returned when computing deterministic generation stability metrics.
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
pub enum GenerationStabilityError {
    /// Attempted to summarize an empty observation slice.
    #[error("cannot summarize generation stability over zero observations")]
    EmptyObservations,
    /// Attempted to measure repetition over zero tokens or zero sections.
    #[error("cannot compute repetition metrics for an empty token sequence")]
    EmptyTokenSequence,
    /// Provided a minimum loop cycle count below 2.
    #[error("minimum loop full cycles must be at least 2, got {min_full_cycles}")]
    InvalidMinLoopFullCycles {
        /// Invalid minimum full-cycle threshold.
        min_full_cycles: usize,
    },
    /// Provided an invalid period scan range (`min_period == 0` or `min_period > max_period`).
    #[error("invalid periodic cycle range [{min_period}..={max_period}]")]
    InvalidPeriodRange {
        /// Inclusive lower period bound.
        min_period: usize,
        /// Inclusive upper period bound.
        max_period: usize,
    },
    /// Provided a zero n-gram order.
    #[error("n-gram order must be at least 1")]
    ZeroNgramOrder,
}
