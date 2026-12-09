use serde_json::Value;

#[must_use]
pub fn most_probable_option_indices(decision_response: &Value) -> Option<Vec<usize>> {
    decision_response
        .pointer("/question_scores")
        .and_then(Value::as_array)
        .and_then(|question_scores| {
            question_scores
                .iter()
                .map(|question_score| {
                    question_score
                        .pointer("/option_scores")
                        .and_then(Value::as_array)
                        .and_then(|option_scores| {
                            option_scores
                                .iter()
                                .map(|option_score| {
                                    option_score.pointer("/probability").and_then(Value::as_f64)
                                })
                                .collect::<Option<Vec<f64>>>()
                        })
                        .and_then(|probabilities| {
                            probabilities
                                .iter()
                                .enumerate()
                                .max_by(|(_, left), (_, right)| left.total_cmp(right))
                                .map(|(option_index, _)| option_index)
                        })
                })
                .collect()
        })
}
