use crate::f32_rounded_toward_zero::f32_rounded_toward_zero;
use crate::fused_term::FusedTerm;
use crate::mma_reference_error::MmaReferenceError;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TruncatedFusedAdder {
    pub fraction_bits: i32,
    pub zero_term_alignment_exponent: i32,
}

impl TruncatedFusedAdder {
    /// # Errors
    ///
    /// Returns [`MmaReferenceError::TermUlpAboveKeptFraction`] for a term finer than its own alignment, or [`MmaReferenceError::FusedSumExceedsI128`] for a sum beyond 128 bits.
    pub fn sum(self, terms: &[FusedTerm]) -> Result<f32, MmaReferenceError> {
        let maximum_exponent = terms
            .iter()
            .map(
                |&FusedTerm {
                     term_alignment_exponent,
                     ..
                 }| term_alignment_exponent,
            )
            .fold(i32::MIN, i32::max);
        let lowest_kept_exponent = maximum_exponent.saturating_sub(self.fraction_bits);

        terms
            .iter()
            .try_fold(0_i128, |sum, &FusedTerm { value, .. }| {
                let right_shift =
                    u32::try_from(lowest_kept_exponent.saturating_sub(value.ulp_exponent)).ok();
                let not_alignable = MmaReferenceError::TermUlpAboveKeptFraction {
                    significand: value.significand,
                    ulp_exponent: value.ulp_exponent,
                    fraction_bits: self.fraction_bits,
                    maximum_exponent,
                };

                right_shift.ok_or(not_alignable).and_then(|right_shift| {
                    let kept_magnitude = value
                        .significand
                        .unsigned_abs()
                        .wrapping_shr(right_shift.min(u128::BITS - 1))
                        .cast_signed();

                    sum.checked_add(if value.significand < 0 {
                        kept_magnitude.wrapping_neg()
                    } else {
                        kept_magnitude
                    })
                    .ok_or(MmaReferenceError::FusedSumExceedsI128)
                })
            })
            .map(|sum| f32_rounded_toward_zero(sum, lowest_kept_exponent))
    }
}
