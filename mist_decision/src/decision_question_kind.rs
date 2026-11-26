use crate::choice_option::ChoiceOption;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DecisionQuestionKind {
    Choice {
        options: Vec<ChoiceOption>,
    },
    Score {
        levels: Vec<String>,
    },
    YesOrNo {
        no_description: Option<String>,
        yes_description: Option<String>,
    },
}
