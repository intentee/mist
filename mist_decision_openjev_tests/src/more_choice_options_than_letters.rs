use mist_decision_request::choice_option::ChoiceOption;

#[must_use]
pub fn more_choice_options_than_letters() -> Vec<ChoiceOption> {
    (0..53)
        .map(|key| ChoiceOption {
            key: key.to_string(),
            description: None,
        })
        .collect()
}
