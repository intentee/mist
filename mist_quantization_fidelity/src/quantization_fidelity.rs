use mist_decision_family_codec_trait::option_score::OptionScore;
use mist_decision_family_codec_trait::question_scores::QuestionScores;

use crate::accuracy_difference_interval::AccuracyDifferenceInterval;
use crate::compared_record::ComparedRecord;
use crate::paired_question_outcome::PairedQuestionOutcome;
use crate::paired_record_outcomes::PairedRecordOutcomes;
use crate::quantization_fidelity_error::QuantizationFidelityError;

#[derive(Clone, Copy, Debug, PartialEq)]
struct ComparedQuestion {
    outcome: PairedQuestionOutcome,
    answer_changed: bool,
    largest_probability_difference: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizationFidelity {
    pub quantized_minus_reference_accuracy: AccuracyDifferenceInterval,
    pub question_count: usize,
    pub changed_answer_count: usize,
    pub largest_probability_difference: f64,
}

impl QuantizationFidelity {
    /// # Errors
    ///
    /// Returns the [`QuantizationFidelityError`] of records whose expected answers, reference and quantized scores do not pair question by question and option by option, of an answer tied between options, or of records the paired bootstrap cannot resample.
    pub fn of_compared_records(
        records: &[ComparedRecord],
    ) -> Result<Self, QuantizationFidelityError> {
        records
            .iter()
            .enumerate()
            .map(|(record_index, record)| Self::compared_questions(record_index, record))
            .collect::<Result<Vec<Vec<ComparedQuestion>>, QuantizationFidelityError>>()
            .and_then(|compared_records| {
                AccuracyDifferenceInterval::of_paired_records(
                    &compared_records
                        .iter()
                        .map(|questions| PairedRecordOutcomes {
                            questions: questions
                                .iter()
                                .map(|&ComparedQuestion { outcome, .. }| outcome)
                                .collect(),
                        })
                        .collect::<Vec<PairedRecordOutcomes>>(),
                )
                .map(|quantized_minus_reference_accuracy| {
                    let questions = compared_records.iter().flatten();

                    Self {
                        quantized_minus_reference_accuracy,
                        question_count: questions.clone().count(),
                        changed_answer_count: questions
                            .clone()
                            .filter(|&&ComparedQuestion { answer_changed, .. }| answer_changed)
                            .count(),
                        largest_probability_difference: questions
                            .map(
                                |&ComparedQuestion {
                                     largest_probability_difference,
                                     ..
                                 }| largest_probability_difference,
                            )
                            .fold(0.0, f64::max),
                    }
                })
            })
    }

    fn answer(
        record_index: usize,
        question_index: usize,
        QuestionScores { option_scores, .. }: &QuestionScores,
    ) -> Result<usize, QuantizationFidelityError> {
        let largest_probability = option_scores
            .iter()
            .map(|&OptionScore { probability, .. }| probability)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut answers = option_scores
            .iter()
            .enumerate()
            .filter(|&(_, &OptionScore { probability, .. })| {
                probability.total_cmp(&largest_probability).is_eq()
            })
            .map(|(option_index, _)| option_index);

        answers.next().filter(|_| answers.next().is_none()).ok_or(
            QuantizationFidelityError::AnswerNotUnique {
                record_index,
                question_index,
            },
        )
    }

    fn compared_questions(
        record_index: usize,
        ComparedRecord {
            expected_option_index_of_each_question,
            reference_scores,
            quantized_scores,
        }: &ComparedRecord,
    ) -> Result<Vec<ComparedQuestion>, QuantizationFidelityError> {
        if reference_scores.len() != expected_option_index_of_each_question.len()
            || quantized_scores.len() != expected_option_index_of_each_question.len()
        {
            return Err(QuantizationFidelityError::QuestionCountsDiffer { record_index });
        }

        expected_option_index_of_each_question
            .iter()
            .zip(reference_scores.iter().zip(quantized_scores))
            .enumerate()
            .map(
                |(question_index, (&expected_option_index, (reference, quantized)))| {
                    if reference.option_scores.len() != quantized.option_scores.len() {
                        return Err(QuantizationFidelityError::OptionCountsDiffer {
                            record_index,
                            question_index,
                        });
                    }

                    Self::answer(record_index, question_index, reference).and_then(
                        |reference_answer| {
                            Self::answer(record_index, question_index, quantized).map(
                                |quantized_answer| ComparedQuestion {
                                    outcome: PairedQuestionOutcome {
                                        reference_correct: reference_answer
                                            == expected_option_index,
                                        quantized_correct: quantized_answer
                                            == expected_option_index,
                                    },
                                    answer_changed: reference_answer != quantized_answer,
                                    largest_probability_difference: reference
                                        .option_scores
                                        .iter()
                                        .zip(&quantized.option_scores)
                                        .map(|(reference_option, quantized_option)| {
                                            (reference_option.probability
                                                - quantized_option.probability)
                                                .abs()
                                        })
                                        .fold(0.0, f64::max),
                                },
                            )
                        },
                    )
                },
            )
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use mist_decision_family_codec_trait::option_score::OptionScore;
    use mist_decision_family_codec_trait::question_scores::QuestionScores;

    use super::QuantizationFidelity;
    use crate::compared_record::ComparedRecord;
    use crate::quantization_fidelity_error::QuantizationFidelityError;

    fn scores(probabilities: &[f64]) -> QuestionScores {
        QuestionScores {
            question_name: "question".to_owned(),
            option_scores: probabilities
                .iter()
                .map(|&probability| OptionScore {
                    score: probability.ln(),
                    probability,
                })
                .collect(),
        }
    }

    fn record(reference: &[f64], quantized: &[f64]) -> ComparedRecord {
        ComparedRecord {
            expected_option_index_of_each_question: vec![0],
            reference_scores: vec![scores(reference)],
            quantized_scores: vec![scores(quantized)],
        }
    }

    #[test]
    fn changed_answers_and_the_largest_probability_difference_are_counted() {
        let fidelity = QuantizationFidelity::of_compared_records(&[
            record(&[0.75, 0.25], &[0.25, 0.75]),
            record(&[0.875, 0.125], &[0.75, 0.25]),
        ]);

        assert!(
            matches!(
                fidelity,
                Ok(QuantizationFidelity {
                    question_count: 2,
                    changed_answer_count: 1,
                    largest_probability_difference,
                    ..
                }) if largest_probability_difference.total_cmp(&0.5).is_eq()
            ),
            "{fidelity:?}"
        );
    }

    #[test]
    fn answer_tied_between_options_is_rejected() {
        assert!(matches!(
            QuantizationFidelity::of_compared_records(&[record(&[0.5, 0.5], &[0.75, 0.25])]),
            Err(QuantizationFidelityError::AnswerNotUnique {
                record_index: 0,
                question_index: 0
            })
        ));
    }

    #[test]
    fn record_whose_scores_answer_fewer_questions_than_expected_is_rejected() {
        assert!(matches!(
            QuantizationFidelity::of_compared_records(&[ComparedRecord {
                expected_option_index_of_each_question: vec![0, 1],
                ..record(&[0.75, 0.25], &[0.75, 0.25])
            }]),
            Err(QuantizationFidelityError::QuestionCountsDiffer { record_index: 0 })
        ));
    }

    #[test]
    fn question_scored_over_different_options_is_rejected() {
        assert!(matches!(
            QuantizationFidelity::of_compared_records(&[record(&[0.75, 0.25], &[0.5, 0.25, 0.25])]),
            Err(QuantizationFidelityError::OptionCountsDiffer {
                record_index: 0,
                question_index: 0
            })
        ));
    }
}
