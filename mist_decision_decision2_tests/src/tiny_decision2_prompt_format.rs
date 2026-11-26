use mist_decision_decision2::decision2_prompt_format::Decision2PromptFormat;

#[must_use]
pub const fn tiny_decision2_prompt_format() -> Decision2PromptFormat {
    Decision2PromptFormat {
        min_options: 2,
        max_choice_options: 3,
        max_score_levels: 3,
    }
}
