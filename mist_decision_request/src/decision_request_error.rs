use thiserror::Error;

#[derive(Debug, Error)]
pub enum DecisionRequestError {
    #[error("the choice question {question_name} declares the option {key} more than once")]
    ChoiceOptionDuplicated { question_name: String, key: String },
    #[error("the decision request has no questions")]
    NoQuestions,
    #[error("the question {question_name} has no options")]
    QuestionWithoutOptions { question_name: String },
    #[error("the question name {question_name} is used more than once")]
    QuestionNameDuplicated { question_name: String },
}
