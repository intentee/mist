use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_philox::philox4x32_10::Philox4x32_10;

use crate::constants::BOOTSTRAP_RESAMPLE_COUNT;
use crate::constants::INTERVAL_LOWER_SORTED_INDEX;
use crate::constants::INTERVAL_UPPER_SORTED_INDEX;
use crate::constants::PHILOX_WORD_VALUE_COUNT;
use crate::constants::RESAMPLING_PHILOX_KEY;
use crate::paired_question_outcome::PairedQuestionOutcome;
use crate::paired_record_outcomes::PairedRecordOutcomes;
use crate::quantization_fidelity_error::QuantizationFidelityError;

#[derive(Clone, Copy, Debug, PartialEq)]
struct RecordTally {
    correct_difference: f64,
    question_count: f64,
}

#[derive(Clone, Copy, Debug)]
struct RecordIndexRejectionSampling {
    record_count: NonZeroU64,
    smallest_accepted_low_product_word: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AccuracyDifferenceInterval {
    pub lower: f64,
    pub upper: f64,
}

impl AccuracyDifferenceInterval {
    /// # Errors
    ///
    /// Returns the [`QuantizationFidelityError`] of no records, of a record without questions, or of more records than the resampling stream counts.
    pub fn of_paired_records(
        records: &[PairedRecordOutcomes],
    ) -> Result<Self, QuantizationFidelityError> {
        u32::try_from(records.len())
            .map_err(QuantizationFidelityError::RecordCountExceedsU32)
            .and_then(|record_count| {
                NonZeroU32::new(record_count).ok_or(QuantizationFidelityError::NoRecords)
            })
            .and_then(|record_count| {
                records
                    .iter()
                    .enumerate()
                    .map(|(record_index, record)| Self::tally(record_index, record))
                    .collect::<Result<Vec<RecordTally>, QuantizationFidelityError>>()
                    .and_then(|tallies| Self::resampled(&tallies, record_count))
            })
    }

    fn percentile_interval(mut differences: Vec<f64>) -> Result<Self, QuantizationFidelityError> {
        differences.sort_by(f64::total_cmp);

        differences
            .get(INTERVAL_LOWER_SORTED_INDEX)
            .copied()
            .zip(differences.get(INTERVAL_UPPER_SORTED_INDEX).copied())
            .map(|(lower, upper)| Self { lower, upper })
            .ok_or(QuantizationFidelityError::IntervalIndexOutsideResamples {
                resample_count: differences.len(),
            })
    }

    fn resampled(
        tallies: &[RecordTally],
        record_count: NonZeroU32,
    ) -> Result<Self, QuantizationFidelityError> {
        let philox = Philox4x32_10::new(RESAMPLING_PHILOX_KEY);
        let record_count_in_u64 = NonZeroU64::from(record_count);
        let record_index_rejection_sampling = RecordIndexRejectionSampling {
            record_count: record_count_in_u64,
            smallest_accepted_low_product_word: PHILOX_WORD_VALUE_COUNT % record_count_in_u64,
        };

        (0..BOOTSTRAP_RESAMPLE_COUNT)
            .map(|resample| {
                (0..record_count.get())
                    .map(|draw| {
                        Self::resampled_record_index(
                            philox,
                            resample,
                            draw,
                            &record_index_rejection_sampling,
                        )
                        .ok_or(QuantizationFidelityError::RecordIndexDrawFailed { resample, draw })
                        .and_then(|record_index| {
                            tallies.get(record_index).ok_or(
                                QuantizationFidelityError::ResampledRecordOutsideRecords {
                                    record_index,
                                    record_count: tallies.len(),
                                },
                            )
                        })
                    })
                    .try_fold(
                        RecordTally {
                            correct_difference: 0.0,
                            question_count: 0.0,
                        },
                        |RecordTally {
                             correct_difference: total_correct_difference,
                             question_count: total_question_count,
                         },
                         tally| {
                            tally.map(
                                |&RecordTally {
                                     correct_difference,
                                     question_count,
                                 }| RecordTally {
                                    correct_difference: total_correct_difference
                                        + correct_difference,
                                    question_count: total_question_count + question_count,
                                },
                            )
                        },
                    )
                    .map(
                        |RecordTally {
                             correct_difference,
                             question_count,
                         }| correct_difference / question_count,
                    )
            })
            .collect::<Result<Vec<f64>, QuantizationFidelityError>>()
            .and_then(Self::percentile_interval)
    }

    fn resampled_record_index(
        philox: Philox4x32_10,
        resample: u32,
        draw: u32,
        &RecordIndexRejectionSampling {
            record_count,
            smallest_accepted_low_product_word,
        }: &RecordIndexRejectionSampling,
    ) -> Option<usize> {
        (0..=u32::MAX)
            .map(|attempt| {
                let [word, ..] = philox.block([resample, draw, attempt, 0]);

                u64::from(word).saturating_mul(record_count.get())
            })
            .find(|product| {
                product
                    .checked_rem(PHILOX_WORD_VALUE_COUNT)
                    .is_some_and(|low_word| low_word >= smallest_accepted_low_product_word)
            })
            .and_then(|product| product.checked_div(PHILOX_WORD_VALUE_COUNT))
            .and_then(|record_index| usize::try_from(record_index).ok())
    }

    fn tally(
        record_index: usize,
        PairedRecordOutcomes { questions }: &PairedRecordOutcomes,
    ) -> Result<RecordTally, QuantizationFidelityError> {
        if questions.is_empty() {
            return Err(QuantizationFidelityError::RecordWithoutQuestions { record_index });
        }

        Ok(questions.iter().fold(
            RecordTally {
                correct_difference: 0.0,
                question_count: 0.0,
            },
            |RecordTally {
                 correct_difference,
                 question_count,
             },
             &PairedQuestionOutcome {
                 reference_correct,
                 quantized_correct,
             }| RecordTally {
                correct_difference: correct_difference + f64::from(u8::from(quantized_correct))
                    - f64::from(u8::from(reference_correct)),
                question_count: question_count + 1.0,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::AccuracyDifferenceInterval;
    use crate::paired_question_outcome::PairedQuestionOutcome;
    use crate::paired_record_outcomes::PairedRecordOutcomes;
    use crate::quantization_fidelity_error::QuantizationFidelityError;

    fn record(reference_correct: bool, quantized_correct: bool) -> PairedRecordOutcomes {
        PairedRecordOutcomes {
            questions: vec![PairedQuestionOutcome {
                reference_correct,
                quantized_correct,
            }],
        }
    }

    #[test]
    fn quantized_right_where_the_reference_was_wrong_on_every_question_gives_an_accuracy_difference_interval_of_exactly_one()
     {
        assert_eq!(
            AccuracyDifferenceInterval::of_paired_records(&[
                record(false, true),
                record(false, true)
            ])
            .unwrap(),
            AccuracyDifferenceInterval {
                lower: 1.0,
                upper: 1.0
            }
        );
    }

    #[test]
    fn balanced_gains_and_losses_give_an_interval_around_zero() {
        let records: Vec<PairedRecordOutcomes> = (0..40)
            .map(|index| record(index % 2 == 0, index % 2 == 1))
            .collect();
        let interval = AccuracyDifferenceInterval::of_paired_records(&records).unwrap();

        assert!(interval.lower < 0.0 && 0.0 < interval.upper, "{interval:?}");
    }

    #[test]
    fn interval_ends_at_the_50th_and_1950th_smallest_of_2000_resampled_differences() {
        assert_eq!(
            AccuracyDifferenceInterval::percentile_interval(
                (0..2_000).rev().map(f64::from).collect()
            )
            .unwrap(),
            AccuracyDifferenceInterval {
                lower: 49.0,
                upper: 1_949.0
            }
        );
    }

    #[test]
    fn no_records_are_rejected() {
        assert!(matches!(
            AccuracyDifferenceInterval::of_paired_records(&[]),
            Err(QuantizationFidelityError::NoRecords)
        ));
    }

    #[test]
    fn record_without_questions_is_rejected() {
        assert!(matches!(
            AccuracyDifferenceInterval::of_paired_records(&[
                record(true, true),
                PairedRecordOutcomes {
                    questions: Vec::new()
                }
            ]),
            Err(QuantizationFidelityError::RecordWithoutQuestions { record_index: 1 })
        ));
    }
}
