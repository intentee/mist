use mist_decision_kev::kev_prompt_format::KevPromptFormat;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;

#[must_use]
pub const fn tiny_kev_prompt() -> KevPromptFormat {
    KevPromptFormat {
        markers: KevPromptMarkers {
            state_start: 256,
            question_start: 257,
            option_start: 258,
            option_end: 259,
            decision_point: 260,
        },
        max_option_count: 3,
    }
}
