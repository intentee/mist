use std::num::NonZeroU32;

use mist_f64_transformer::rotary_position_embedding::RotaryPositionEmbedding;
use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;

use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug, PartialEq)]
pub struct RotatedHeadsReference {
    pub heads: Vec<f64>,
    pub positions: Vec<u32>,
    pub rotary_base: f64,
    pub head_count: NonZeroU32,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}

impl RotatedHeadsReference {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that do not fit `usize`.
    pub fn reference_output_heads(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.rotated_dimension_count()
            .and_then(|rotated_dimension_count| {
                let embedding =
                    RotaryPositionEmbedding::new(self.rotary_base, rotated_dimension_count);

                self.map_heads(|head, position| embedding.rotate(head, position))
            })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of dimensions that do not fit `usize`.
    pub fn sums_of_absolute_rotation_terms(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.inverse_frequencies().and_then(|inverse_frequencies| {
            self.map_heads(|head, position| {
                let pair_count = inverse_frequencies.len();
                let first_halves = head.iter().take(pair_count);
                let second_halves = head.iter().skip(pair_count).take(pair_count);
                let factors: Vec<[f64; 2]> = inverse_frequencies
                    .iter()
                    .map(|inverse_frequency| {
                        let angle = f64::from(position) * inverse_frequency;
                        let angle_allowance = angle.abs() * f64::EPSILON;

                        [
                            angle.cos().abs() + angle_allowance,
                            angle.sin().abs() + angle_allowance,
                        ]
                    })
                    .collect();
                let rotated_first = first_halves
                    .clone()
                    .zip(second_halves.clone())
                    .zip(&factors)
                    .map(|((first, second), [cosine, sine])| {
                        first.abs().mul_add(*cosine, second.abs() * sine)
                    });
                let rotated_second: Vec<f64> = first_halves
                    .zip(second_halves)
                    .zip(&factors)
                    .map(|((first, second), [cosine, sine])| {
                        second.abs().mul_add(*cosine, first.abs() * sine)
                    })
                    .collect();

                rotated_first
                    .chain(rotated_second)
                    .chain(
                        head.iter()
                            .skip(pair_count.saturating_mul(2))
                            .map(|value| value.abs()),
                    )
                    .collect()
            })
        })
    }

    fn inverse_frequencies(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.rotated_dimension_count()
            .map(|rotated_dimension_count| {
                RotaryInverseFrequencies::new(self.rotary_base, rotated_dimension_count).values
            })
    }

    fn map_heads(
        &self,
        head_values: impl Fn(&[f64], u32) -> Vec<f64>,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        usize::try_from(self.head_column_count.get())
            .and_then(|head_column_count| {
                usize::try_from(self.head_count.get())
                    .map(|head_count| [head_column_count, head_count])
            })
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .map(|[head_column_count, head_count]| {
                self.heads
                    .chunks(head_column_count.saturating_mul(head_count))
                    .zip(&self.positions)
                    .flat_map(|(token_heads, &position)| {
                        token_heads
                            .chunks(head_column_count)
                            .flat_map(|head| head_values(head, position))
                            .collect::<Vec<f64>>()
                    })
                    .collect()
            })
    }

    fn rotated_dimension_count(&self) -> Result<u32, KernelFamiliesTestsError> {
        self.rotated_pair_count
            .get()
            .checked_mul(2)
            .ok_or(KernelFamiliesTestsError::RotatedDimensionCountOverflow)
    }
}
