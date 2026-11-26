use mist_decision_kev::kev_error::KevError;
use mist_decision_kev::kev_prompt_format::KevPromptFormat;
use mist_decision_kev::kev_prompt_markers::KevPromptMarkers;
use mist_tokenizer::model_tokenizer::ModelTokenizer;

/// # Errors
///
/// Returns the [`KevError`] of a tokenizer that cannot encode the names of yes-or-no options.
pub fn tiny_kev_prompt(tokenizer: &ModelTokenizer) -> Result<KevPromptFormat, KevError> {
    KevPromptFormat::new(
        KevPromptMarkers {
            state_start: 256,
            question_start: 257,
            option_start: 258,
            option_end: 259,
            decision_point: 260,
        },
        tokenizer,
        3,
    )
}
