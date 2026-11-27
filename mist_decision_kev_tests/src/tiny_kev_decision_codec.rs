use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::model_tokenizer::ModelTokenizer;
use mist_tokenizer_json::tokenizer_json::TokenizerJson;

use crate::tiny_kev_error::TinyKevError;
use crate::tiny_kev_pointer_head_entries::tiny_kev_pointer_head_entries;
use crate::tiny_kev_prompt::tiny_kev_prompt;
use crate::written_kev_pointer_head::WrittenKevPointerHead;

const TINY_KEV_POINTER_HEAD_LAYOUT: KevPointerHeadLayout = KevPointerHeadLayout {
    record_directory: "head",
    hidden_dimension: NonZeroUsize::MIN.saturating_add(1),
    pointer_dimension: NonZeroU16::MIN.saturating_add(1),
    ignored_entry_keys: &["lora"],
};

/// # Errors
///
/// Returns the [`TinyKevError`] of a tiny head or tokenizer that cannot be written, read or opened.
pub fn tiny_kev_decision_codec() -> Result<KevDecisionCodec, TinyKevError> {
    let head = WrittenKevPointerHead::write(&tiny_kev_pointer_head_entries(2, 2))
        .map_err(TinyKevError::HeadNotWritten)?;
    let tokenizer = TokenizerJson::read(&tiny_byte_level_tokenizer_path())
        .map_err(TinyKevError::TokenizerJsonNotReadable)
        .and_then(|tokenizer_json| {
            ModelTokenizer::new(&tokenizer_json).map_err(TinyKevError::TokenizerNotOpenable)
        })?;

    tiny_kev_prompt(&tokenizer)
        .and_then(|prompt| {
            KevPointerHead::read(&head.path, &TINY_KEV_POINTER_HEAD_LAYOUT).map(|pointer_head| {
                KevDecisionCodec {
                    prompt,
                    pointer_head,
                    tokenizer,
                }
            })
        })
        .map_err(TinyKevError::Kev)
}
