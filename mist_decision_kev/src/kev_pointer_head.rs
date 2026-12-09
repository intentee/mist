use std::collections::BTreeMap;
use std::path::Path;

use mist_f64_affine_layer::affine_map::AffineMap;
use mist_f64_vector_math::dot_product::dot_product;
use mist_tokenized_decision_request::decision_row_readout_vectors::DecisionRowReadoutVectors;
use mist_torch_checkpoint::pickle_dict_entry::PickleDictEntry;
use mist_torch_checkpoint::pickle_value::PickleValue;
use mist_torch_checkpoint::torch_checkpoint::TorchCheckpoint;
use mist_torch_checkpoint::torch_tensor::TorchTensor;

use crate::kev_error::KevError;
use crate::kev_pointer_head_layout::KevPointerHeadLayout;

#[derive(Clone, Debug, PartialEq)]
pub struct KevPointerHead {
    query: AffineMap,
    key: AffineMap,
    pub readout_temperature: f64,
    score_scale: f64,
}

impl KevPointerHead {
    /// # Errors
    ///
    /// Returns the [`KevError`] of a head checkpoint that cannot be read, or that does not hold exactly the entries the head consumes and ignores, with the shapes its layout states.
    pub fn read(path: &Path, layout: &KevPointerHeadLayout) -> Result<Self, KevError> {
        TorchCheckpoint::read(path, layout.record_directory)
            .map_err(KevError::HeadCheckpointNotReadable)
            .and_then(|TorchCheckpoint { root }| Self::from_root(root, layout))
    }

    fn from_root(root: PickleValue, layout: &KevPointerHeadLayout) -> Result<Self, KevError> {
        let PickleValue::Dict(root_entries) = root else {
            return Err(KevError::HeadCheckpointRootNotADict);
        };
        let mut root_entries = Self::exact_entries(
            root_entries,
            "",
            &["head", "temperature"],
            layout.ignored_entry_keys,
        )?;
        let Some(PickleValue::Float(temperature)) = root_entries.remove("temperature") else {
            return Err(KevError::HeadCheckpointEntryMalformed {
                key: "temperature".to_owned(),
            });
        };
        let Some(PickleValue::OrderedDictWithState {
            entries: tensor_entries,
            ..
        }) = root_entries.remove("head")
        else {
            return Err(KevError::HeadCheckpointEntryMalformed {
                key: "head".to_owned(),
            });
        };
        let mut tensors = Self::exact_entries(
            tensor_entries,
            "head.",
            &["q.weight", "q.bias", "k.weight", "k.bias"],
            &[],
        )?;

        Self::affine_map(&mut tensors, "q", layout).and_then(|query| {
            Self::affine_map(&mut tensors, "k", layout).map(|key| Self {
                query,
                key,
                readout_temperature: temperature,
                score_scale: f64::from(layout.pointer_dimension.get()).sqrt().recip(),
            })
        })
    }

    /// # Errors
    ///
    /// Returns [`KevError::ReadoutVectorWidthMismatch`] when a vector is not as wide as the head's input, or [`KevError::DecisionPointVectorMissing`] when the row output holds no decision point row after its option rows.
    pub fn option_scores(
        &self,
        DecisionRowReadoutVectors { vectors }: &DecisionRowReadoutVectors,
    ) -> Result<Vec<f64>, KevError> {
        let expected_width = self.query.input_width.get();

        vectors
            .iter()
            .find(|vector| vector.len() != expected_width)
            .map_or(Ok(vectors), |vector| {
                Err(KevError::ReadoutVectorWidthMismatch {
                    expected_width,
                    actual_width: vector.len(),
                })
            })?
            .split_last()
            .map(|(decision_point_row, option_rows)| {
                let query = self.query.apply(decision_point_row);

                option_rows
                    .iter()
                    .map(|option_row| {
                        dot_product(&self.key.apply(option_row), &query) * self.score_scale
                            / self.readout_temperature
                    })
                    .collect()
            })
            .ok_or(KevError::DecisionPointVectorMissing {
                readout_vector_count: vectors.len(),
            })
    }

    fn affine_map(
        tensors: &mut BTreeMap<String, PickleValue>,
        prefix: &str,
        KevPointerHeadLayout {
            hidden_dimension,
            pointer_dimension,
            ..
        }: &KevPointerHeadLayout,
    ) -> Result<AffineMap, KevError> {
        Self::tensor_values(
            tensors,
            &format!("{prefix}.weight"),
            &[usize::from(pointer_dimension.get()), hidden_dimension.get()],
        )
        .and_then(|weight| {
            Self::tensor_values(
                tensors,
                &format!("{prefix}.bias"),
                &[usize::from(pointer_dimension.get())],
            )
            .map(|bias| AffineMap {
                weight,
                bias,
                input_width: *hidden_dimension,
            })
        })
    }

    fn exact_entries(
        entries: Vec<PickleDictEntry<PickleValue>>,
        key_prefix: &str,
        consumed_keys: &[&str],
        ignored_keys: &[&str],
    ) -> Result<BTreeMap<String, PickleValue>, KevError> {
        let mut entries_by_key = BTreeMap::new();

        for PickleDictEntry { key, value } in entries {
            let PickleValue::String(key) = key else {
                return Err(KevError::HeadCheckpointEntryUnexpected {
                    key: format!("{key_prefix}{key:?}"),
                });
            };

            if !consumed_keys.contains(&key.as_str()) && !ignored_keys.contains(&key.as_str()) {
                return Err(KevError::HeadCheckpointEntryUnexpected {
                    key: format!("{key_prefix}{key}"),
                });
            }

            if entries_by_key.contains_key(&key) {
                return Err(KevError::HeadCheckpointEntryDuplicated {
                    key: format!("{key_prefix}{key}"),
                });
            }

            entries_by_key.insert(key, value);
        }

        consumed_keys
            .iter()
            .chain(ignored_keys)
            .find(|key| !entries_by_key.contains_key(**key))
            .map_or(Ok(entries_by_key), |key| {
                Err(KevError::HeadCheckpointEntryMissing {
                    key: format!("{key_prefix}{key}"),
                })
            })
    }

    fn tensor_values(
        tensors: &mut BTreeMap<String, PickleValue>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f64>, KevError> {
        match tensors.remove(name) {
            Some(PickleValue::Tensor(TorchTensor { shape, values })) if shape == expected_shape => {
                Ok(values)
            }
            Some(PickleValue::Tensor(TorchTensor { shape, .. })) => {
                Err(KevError::HeadTensorShapeMismatch {
                    name: name.to_owned(),
                    expected: expected_shape.to_vec(),
                    actual: shape,
                })
            }
            _ => Err(KevError::HeadCheckpointEntryMalformed {
                key: format!("head.{name}"),
            }),
        }
    }
}
