use std::sync::Arc;

use mist_tokenizer::model_tokenizer::ModelTokenizer;

use crate::decision_codec_error::DecisionCodecError;
use crate::option_label_entry::OptionLabelEntry;

/// Deterministic table of single-token uppercase option labels (`A`..`Z`, `AA`..`ZZ`) derived from a tokenizer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OptionLabelTable {
    entries: Vec<OptionLabelEntry>,
}

impl OptionLabelTable {
    /// Builds the ordered table of single-token option labels directly from `tokenizer`.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionCodecError::InsufficientSingleTokenLabels`] when fewer than two single-token uppercase labels exist.
    pub fn from_tokenizer(tokenizer: &ModelTokenizer) -> Result<Self, DecisionCodecError> {
        Self::from_tokenizer_with_column_limit(tokenizer, usize::MAX)
    }

    /// Builds the ordered table of single-token option labels whose combined selected-logit token count fits within `max_selected_logit_columns`.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionCodecError::InsufficientSingleTokenLabels`] when fewer than two single-token uppercase labels fit within `max_selected_logit_columns`.
    pub fn from_tokenizer_with_column_limit(
        tokenizer: &ModelTokenizer,
        max_selected_logit_columns: usize,
    ) -> Result<Self, DecisionCodecError> {
        let mut entries = Vec::new();
        let mut used_columns = 0_usize;
        for first in b'A'..=b'Z' {
            let label = String::from(char::from(first));
            Self::try_push_label(
                tokenizer,
                label,
                max_selected_logit_columns,
                &mut used_columns,
                &mut entries,
            );
        }
        for first in b'A'..=b'Z' {
            for second in b'A'..=b'Z' {
                let mut label = String::with_capacity(2);
                label.push(char::from(first));
                label.push(char::from(second));
                Self::try_push_label(
                    tokenizer,
                    label,
                    max_selected_logit_columns,
                    &mut used_columns,
                    &mut entries,
                );
            }
        }
        if entries.len() < 2 {
            return Err(DecisionCodecError::InsufficientSingleTokenLabels {
                available: entries.len(),
            });
        }
        Ok(Self { entries })
    }

    #[must_use]
    pub fn entries_for_count(&self, option_count: usize) -> Option<&[OptionLabelEntry]> {
        self.entries.get(..option_count)
    }

    #[must_use]
    pub fn index_of_label(&self, option_count: usize, label: &str) -> Option<usize> {
        self.entries_for_count(option_count)?
            .iter()
            .position(|OptionLabelEntry { label: entry, .. }| entry == label)
    }

    #[must_use]
    pub const fn max_option_count(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn option_label_token_ids(entries: &[OptionLabelEntry]) -> Arc<[u32]> {
        let mut token_ids = Vec::with_capacity(entries.len().saturating_mul(2));
        for &OptionLabelEntry {
            primary_token_id,
            leading_space_token_id,
            ..
        } in entries
        {
            token_ids.push(primary_token_id);
            if let Some(spaced_id) = leading_space_token_id {
                token_ids.push(spaced_id);
            }
        }
        Arc::from(token_ids)
    }

    /// Returns the label entries for `option_count` options, validating minimum and maximum bounds.
    ///
    /// # Errors
    ///
    /// Returns [`DecisionCodecError::InsufficientOptions`] or [`DecisionCodecError::TooManyOptions`].
    pub fn validated_entries(
        &self,
        question_index: usize,
        option_count: usize,
    ) -> Result<&[OptionLabelEntry], DecisionCodecError> {
        if option_count < 2 {
            return Err(DecisionCodecError::InsufficientOptions {
                question_index,
                option_count,
            });
        }
        self.entries_for_count(option_count)
            .ok_or(DecisionCodecError::TooManyOptions {
                question_index,
                option_count,
                max_supported: self.max_option_count(),
            })
    }

    fn try_push_label(
        tokenizer: &ModelTokenizer,
        label: String,
        max_selected_logit_columns: usize,
        used_columns: &mut usize,
        entries: &mut Vec<OptionLabelEntry>,
    ) {
        if let Ok(encoded) = tokenizer.encode(&label)
            && let [primary_token_id] = encoded.as_slice()
        {
            let spaced = format!(" {label}");
            let leading_space_token_id =
                tokenizer
                    .encode(&spaced)
                    .ok()
                    .and_then(|ids| match ids.as_slice() {
                        [spaced_id] if *spaced_id != *primary_token_id => Some(*spaced_id),
                        _ => None,
                    });
            let needed_columns =
                1_usize.saturating_add(usize::from(leading_space_token_id.is_some()));
            if used_columns.saturating_add(needed_columns) <= max_selected_logit_columns {
                *used_columns = used_columns.saturating_add(needed_columns);
                entries.push(OptionLabelEntry {
                    label,
                    primary_token_id: *primary_token_id,
                    leading_space_token_id,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use serde_json::json;

    use mist_tokenizer::model_tokenizer::ModelTokenizer;
    use mist_tokenizer::opened_tokenizer::OpenedTokenizer;
    use mist_tokenizer_fixtures::tiny_byte_level_tokenizer_path::tiny_byte_level_tokenizer_path;
    use mist_tokenizer_fixtures::tiny_tokenizer_path::tiny_tokenizer_path;
    use mist_tokenizer_json_file::tokenizer_json::TokenizerJson;

    use super::OptionLabelTable;
    use crate::decision_codec_error::DecisionCodecError;

    #[test]
    fn byte_level_tokenizer_builds_single_token_uppercase_labels() {
        let opened = OpenedTokenizer::open(&tiny_byte_level_tokenizer_path()).unwrap();
        let table = OptionLabelTable::from_tokenizer(&opened.model_tokenizer).unwrap();
        assert_eq!(table.max_option_count(), 26);
        assert_eq!(table.index_of_label(4, "C"), Some(2));
        assert_eq!(table.index_of_label(2, "C"), None);
        assert_eq!(table.index_of_label(99, "A"), None);
        assert_eq!(
            OptionLabelTable::option_label_token_ids(table.entries_for_count(3).unwrap()).len(),
            3
        );
        let capped =
            OptionLabelTable::from_tokenizer_with_column_limit(&opened.model_tokenizer, 5).unwrap();
        assert_eq!(capped.max_option_count(), 5);
        assert!(matches!(
            OptionLabelTable::from_tokenizer_with_column_limit(&opened.model_tokenizer, 1),
            Err(DecisionCodecError::InsufficientSingleTokenLabels { available: 1 })
        ));
    }

    #[test]
    fn tokenizer_with_spaced_label_tokens_records_both_primary_and_spaced_ids() {
        let tokenizer_json = TokenizerJson {
            tokenizer_path: PathBuf::from("synthetic.json"),
            value: json!({
                "version": "1.0",
                "truncation": null,
                "padding": null,
                "added_tokens": [],
                "normalizer": null,
                "pre_tokenizer": null,
                "post_processor": null,
                "decoder": null,
                "model": {
                    "type": "WordLevel",
                    "vocab": {
                        "<unk>": 0,
                        "A": 1,
                        " A": 2,
                        "B": 3,
                        " B": 4
                    },
                    "unk_token": "<unk>"
                }
            }),
        };
        let tokenizer = ModelTokenizer::new(&tokenizer_json).unwrap();
        let table = OptionLabelTable::from_tokenizer(&tokenizer).unwrap();
        let entries = table.validated_entries(0, 2).unwrap();
        assert_eq!(entries.first().unwrap().leading_space_token_id, Some(2));
        assert_eq!(
            OptionLabelTable::option_label_token_ids(entries).as_ref(),
            &[1, 2, 3, 4]
        );
    }

    #[test]
    fn tiny_tokenizer_without_uppercase_labels_is_rejected() {
        let opened = OpenedTokenizer::open(&tiny_tokenizer_path()).unwrap();
        assert!(matches!(
            OptionLabelTable::from_tokenizer(&opened.model_tokenizer),
            Err(DecisionCodecError::InsufficientSingleTokenLabels { available: 0 })
        ));
    }
}
