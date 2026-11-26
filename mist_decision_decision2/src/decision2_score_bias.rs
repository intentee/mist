use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::path::PathBuf;

use serde::de::IgnoredAny;

use crate::decision2_error::Decision2Error;
use crate::decision2_prompt_format::Decision2PromptFormat;
use crate::decision2_score_bias_entries::Decision2ScoreBiasEntries;
use crate::decision2_score_bias_entry::Decision2ScoreBiasEntry;
use crate::decision2_score_bias_file::Decision2ScoreBiasFile;
use crate::decision2_score_bias_format::Decision2ScoreBiasFormat;

#[derive(Clone, Debug, PartialEq)]
pub struct Decision2ScoreBias {
    pub level_offsets: BTreeMap<usize, Vec<f64>>,
}

impl Decision2ScoreBias {
    /// # Errors
    ///
    /// Returns the [`Decision2Error`] of a score bias file that cannot be read or parsed, or whose level counts are not canonical, repeat within or across the files, lie outside the score levels the prompt format renders, or disagree with their offset counts.
    pub fn read(
        paths: &[PathBuf],
        prompt_format: &Decision2PromptFormat,
    ) -> Result<Self, Decision2Error> {
        let mut level_offsets = BTreeMap::new();

        paths
            .iter()
            .try_for_each(|path| {
                Self::file_entries(path).and_then(|entries| {
                    entries.into_iter().try_for_each(|entry| {
                        Self::validated_level_count(&entry, prompt_format).and_then(|level_count| {
                            level_offsets
                                .insert(level_count, entry.offsets)
                                .map_or(Ok(()), |_| {
                                    Err(Decision2Error::ScoreBiasLevelCountDuplicated {
                                        level_count,
                                    })
                                })
                        })
                    })
                })
            })
            .map(|()| Self { level_offsets })
    }

    #[must_use]
    pub fn biased_logits(&self, level_count: usize, logits: Vec<f64>) -> Vec<f64> {
        match self.level_offsets.get(&level_count) {
            Some(offsets) => logits
                .iter()
                .zip(offsets)
                .map(|(logit, offset)| logit + offset)
                .collect(),
            None => logits,
        }
    }

    fn file_entries(path: &Path) -> Result<Vec<Decision2ScoreBiasEntry>, Decision2Error> {
        fs::read(path)
            .map_err(|source| Decision2Error::ScoreBiasFileUnreadable {
                path: path.to_path_buf(),
                source,
            })
            .and_then(|bytes| {
                serde_json::from_slice(&bytes).map_err(|source| {
                    Decision2Error::ScoreBiasFileUnparsable {
                        path: path.to_path_buf(),
                        source,
                    }
                })
            })
            .map(
                |Decision2ScoreBiasFile {
                     fit: IgnoredAny,
                     format: Decision2ScoreBiasFormat::Dev2ScoreBiasV1,
                     model_sha256: IgnoredAny,
                     offsets: Decision2ScoreBiasEntries { entries },
                 }| entries,
            )
    }

    fn validated_level_count(
        Decision2ScoreBiasEntry {
            level_count_key,
            offsets,
        }: &Decision2ScoreBiasEntry,
        &Decision2PromptFormat {
            min_options,
            max_score_levels,
            ..
        }: &Decision2PromptFormat,
    ) -> Result<usize, Decision2Error> {
        let level_count = level_count_key.parse::<usize>().map_err(|source| {
            Decision2Error::ScoreBiasLevelCountNotNumeric {
                level_count_key: level_count_key.clone(),
                source,
            }
        })?;

        if level_count.to_string() != *level_count_key {
            return Err(Decision2Error::ScoreBiasLevelCountNotCanonical {
                level_count_key: level_count_key.clone(),
            });
        }

        if !(min_options..=max_score_levels).contains(&level_count) {
            return Err(Decision2Error::ScoreBiasLevelCountOutOfRange {
                level_count,
                min_level_count: min_options,
                max_level_count: max_score_levels,
            });
        }

        if offsets.len() != level_count {
            return Err(Decision2Error::ScoreBiasOffsetCountMismatch {
                level_count,
                offset_count: offsets.len(),
            });
        }

        Ok(level_count)
    }
}
