use crate::f32_rounded_toward_zero::f32_rounded_toward_zero;
use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TruncatedFusedSum {
    pub fraction_bits: i32,
    pub zero_term_exponent: i32,
}

impl TruncatedFusedSum {
    /// # Errors
    ///
    /// Returns [`MmaReferenceError::TermNotAlignable`] for a term finer than its own alignment, or [`MmaReferenceError::FusedSumOverflow`] for a sum beyond 128 bits.
    pub fn sum(self, terms: &[FusedTerm]) -> Result<f32, MmaReferenceError> {
        let maximum_exponent = terms
            .iter()
            .map(|term| term.alignment_exponent)
            .fold(i32::MIN, i32::max);
        let lowest_kept_exponent = maximum_exponent.saturating_sub(self.fraction_bits);

        terms
            .iter()
            .try_fold(0_i128, |sum, term| {
                let right_shift =
                    u32::try_from(lowest_kept_exponent.saturating_sub(term.value.unit_exponent))
                        .ok();
                let not_alignable = MmaReferenceError::TermNotAlignable {
                    significand: term.value.significand,
                    unit_exponent: term.value.unit_exponent,
                    fraction_bits: self.fraction_bits,
                    maximum_exponent,
                };

                right_shift.ok_or(not_alignable).and_then(|right_shift| {
                    let kept_magnitude = term
                        .value
                        .significand
                        .unsigned_abs()
                        .wrapping_shr(right_shift.min(u128::BITS - 1))
                        .cast_signed();

                    sum.checked_add(if term.value.significand < 0 {
                        kept_magnitude.wrapping_neg()
                    } else {
                        kept_magnitude
                    })
                    .ok_or(MmaReferenceError::FusedSumOverflow)
                })
            })
            .map(|sum| f32_rounded_toward_zero(sum, lowest_kept_exponent))
    }
}
