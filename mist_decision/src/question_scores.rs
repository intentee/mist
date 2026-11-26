use serde::Serialize;

use mist_vector_operations::softmax::softmax;

use crate::decision_error::DecisionError;
use crate::option_score::OptionScore;

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct QuestionScores {
    pub question_name: String,
    pub option_scores: Vec<OptionScore>,
}

impl QuestionScores {
    /// # Errors
    ///
    /// Returns [`DecisionError::OptionScoreNotFinite`] when a score is not finite, so the answer fails alone.
    pub fn from_scores(question_name: String, scores: &[f64]) -> Result<Self, DecisionError> {
        if let Some((option_index, score)) = scores
            .iter()
            .enumerate()
            .find(|(_, score)| !score.is_finite())
        {
            return Err(DecisionError::OptionScoreNotFinite {
                question_name,
                option_index,
                score: *score,
            });
        }

        Ok(Self {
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
}

#[cfg(test)]
mod tests {
    use super::QuestionScores;
    use crate::decision_error::DecisionError;
    use crate::option_score::OptionScore;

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
            Err(DecisionError::OptionScoreNotFinite {
                question_name,
                option_index: 1,
                score,
            }) if question_name == "team" && score.is_nan()
        ));
    }
}
