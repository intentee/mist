/// The option index of a "no" answer: a yes-or-no question lists its no option before its yes option, as `DecisionQuestionKind::YesOrNo` of `mist_decision` declares them and every decision codec scores them.
pub const NO_OPTION_INDEX: usize = 0;

/// The option index of a "yes" answer, the option after [`NO_OPTION_INDEX`].
pub const YES_OPTION_INDEX: usize = 1;
