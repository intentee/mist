use mist_decision_family_codec_trait::question_scores::QuestionScores;

#[derive(Clone, Debug, PartialEq)]
pub struct ComparedRecord {
    pub expected_option_index_of_each_question: Vec<usize>,
    pub reference_scores: Vec<QuestionScores>,
    pub quantized_scores: Vec<QuestionScores>,
}
