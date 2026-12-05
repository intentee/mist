use std::num::NonZeroU16;
use std::num::NonZeroUsize;

use mist_decision_kev::kev_decision_codec::KevDecisionCodec;
use mist_decision_kev::kev_pointer_head::KevPointerHead;
use mist_decision_kev::kev_pointer_head_layout::KevPointerHeadLayout;
use mist_token_byte_table_tests::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
use mist_tokenizer::opened_tokenizer::OpenedTokenizer;

use crate::tiny_kev_error::TinyKevError;
use crate::tiny_kev_pointer_head_entries::tiny_kev_pointer_head_entries;
use crate::tiny_kev_prompt::tiny_kev_prompt;
use crate::written_kev_pointer_head::WrittenKevPointerHead;

/// The layout of the head `tiny_kev_pointer_head_entries(2, 2)` writes: the record directory `head` that `UncompressedZipEntry::torch_checkpoint` names and the published Kev heads declare (`Kev0_8b`), hidden and pointer widths of 2, the chosen small shape of its `q` and `k` tensors, and its one extra entry `lora`, which the published Kev heads also ignore.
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
    let tokenizer = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path())
        .map(
            |OpenedTokenizer {
                 model_tokenizer, ..
             }| model_tokenizer,
        )
        .map_err(TinyKevError::TokenizerNotOpenable)?;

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
