use serde::Serialize;

use mist_f64_vector_math::softmax::softmax;

use crate::option_score::OptionScore;
use crate::question_scores_error::QuestionScoresError;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QuestionScores {
    pub question_name: String,
    pub option_scores: Vec<OptionScore>,
}

impl QuestionScores {
    /// # Errors
    ///
    /// Returns [`QuestionScoresError::OptionScoreNotFinite`] when a score is not finite, so the answer fails alone.
    pub fn from_scores(question_name: String, scores: &[f64]) -> Result<Self, QuestionScoresError> {
        Self::ensure_finite_scores(&question_name, scores).map(|()| Self {
            question_name,
            option_scores: scores
                .iter()
                .zip(softmax(scores))
                .map(|(score, probability)| OptionScore {
                    score: *score,
                    probability,
                })
                .collect(),
        })
    }

    /// # Errors
    ///
    /// Returns [`QuestionScoresError::OptionScoreNotFinite`] when a score is not finite, so the answer fails alone.
    pub fn ensure_finite_scores(
        question_name: &str,
        scores: &[f64],
    ) -> Result<(), QuestionScoresError> {
        scores
            .iter()
            .enumerate()
            .find(|(_, score)| !score.is_finite())
            .map_or(Ok(()), |(option_index, &score)| {
                Err(QuestionScoresError::OptionScoreNotFinite {
                    question_name: question_name.to_owned(),
                    option_index,
                    score,
                })
            })
    }
}

#[cfg(test)]
mod tests {
    use super::QuestionScores;
    use crate::option_score::OptionScore;
    use crate::question_scores_error::QuestionScoresError;

    #[test]
    fn probabilities_are_the_softmax_of_the_scores() {
        assert_eq!(
            QuestionScores::from_scores("team".to_owned(), &[0.0, 3.0_f64.ln()]).unwrap(),
            QuestionScores {
                question_name: "team".to_owned(),
                option_scores: vec![
                    OptionScore {
                        score: 0.0,
                        probability: 0.25,
                    },
                    OptionScore {
                        score: 3.0_f64.ln(),
                        probability: 0.75,
                    },
                ],
            }
        );
    }

    #[test]
    fn non_finite_score_fails_its_answer() {
        assert!(matches!(
            QuestionScores::from_scores("team".to_owned(), &[0.0, f64::NAN]),
            Err(QuestionScoresError::OptionScoreNotFinite {
                question_name,
                option_index: 1,
                score,
            }) if question_name == "team" && score.is_nan()
        ));
    }
}
