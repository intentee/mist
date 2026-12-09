use serde::Deserialize;

use mist_decision_request::decision_question_kind::DecisionQuestionKind;

use crate::native_choice_option::NativeChoiceOption;
use crate::native_option_description::NativeOptionDescription;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum NativeQuestionKind {
    Choice {
        options: Vec<NativeChoiceOption>,
    },
    Score {
        levels: Vec<String>,
    },
    YesOrNo {
        no_description: NativeOptionDescription,
        yes_description: NativeOptionDescription,
    },
}

impl From<NativeQuestionKind> for DecisionQuestionKind {
    fn from(native_question_kind: NativeQuestionKind) -> Self {
        match native_question_kind {
            NativeQuestionKind::Choice { options } => Self::Choice {
                options: options.into_iter().map(Into::into).collect(),
            },
            NativeQuestionKind::Score { levels } => Self::Score { levels },
            NativeQuestionKind::YesOrNo {
                no_description,
                yes_description,
            } => Self::YesOrNo {
                no_description: no_description.into(),
                yes_description: yes_description.into(),
            },
        }
    }
}
