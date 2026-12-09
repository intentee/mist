use thiserror::Error;

#[derive(Debug, Error)]
pub enum QuestionScoresError {
    #[error(
        "option {option_index} of the question {question_name} has the non-finite score {score}"
    )]
    OptionScoreNotFinite {
        question_name: String,
        option_index: usize,
        score: f64,
    },
}
