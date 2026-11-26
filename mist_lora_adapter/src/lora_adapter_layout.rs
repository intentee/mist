use std::collections::BTreeMap;
use std::num::NonZeroU16;

use mist_dtype::dtype::Dtype;
use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
use mist_tensor_schema::tensor_schema::TensorSchema;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::lora_adapter_error::LoraAdapterError;
use crate::lora_target::LoraTarget;

#[derive(Clone, Debug)]
pub struct LoraAdapterLayout {
    pub rank: NonZeroU16,
    pub alpha: f64,
    pub dtype: &'static dyn Dtype,
    pub targets: Vec<LoraTarget>,
}

impl LoraAdapterLayout {
    /// # Errors
    ///
    /// Returns the [`LoraAdapterError`] of a targeted base tensor or an adapter tensor that is missing or holds another number of elements than its target declares.
    pub fn merge_into(
        &self,
        base_tensors: &mut BTreeMap<String, Vec<f64>>,
        adapter_tensors: &BTreeMap<String, Vec<f64>>,
    ) -> Result<(), LoraAdapterError> {
        let rank = usize::from(self.rank.get());
        let scale = self.alpha / f64::from(self.rank.get());

        self.targets.iter().try_for_each(|target| {
            let input_features = target.input_features.get();
            let output_features = target.output_features.get();
            let lora_a = Self::adapter_tensor(
                adapter_tensors,
                target.lora_a_tensor_name(),
                rank.saturating_mul(input_features),
            )?;
            let lora_b = Self::adapter_tensor(
                adapter_tensors,
                target.lora_b_tensor_name(),
                output_features.saturating_mul(rank),
            )?;
            let base_tensor = base_tensors
                .get_mut(&target.base_tensor_name)
                .ok_or_else(|| LoraAdapterError::BaseTensorMissing {
                    name: target.base_tensor_name.clone(),
                })?;
            let expected_base_element_count = output_features.saturating_mul(input_features);

            if base_tensor.len() != expected_base_element_count {
                return Err(LoraAdapterError::BaseTensorSizeMismatch {
                    name: target.base_tensor_name.clone(),
                    expected: expected_base_element_count,
                    actual: base_tensor.len(),
                });
            }

            for (base_row, lora_b_row) in base_tensor
                .chunks_exact_mut(input_features)
                .zip(lora_b.chunks_exact(rank))
            {
                let mut delta_row = vec![0.0; input_features];

                for (lora_b_value, lora_a_row) in
                    lora_b_row.iter().zip(lora_a.chunks_exact(input_features))
                {
                    for (delta_value, lora_a_value) in delta_row.iter_mut().zip(lora_a_row) {
                        *delta_value = lora_b_value.mul_add(*lora_a_value, *delta_value);
                    }
                }

                for (base_value, delta_value) in base_row.iter_mut().zip(delta_row) {
                    *base_value = scale.mul_add(delta_value, *base_value);
                }
            }

            Ok(())
        })
    }

    fn adapter_tensor(
        adapter_tensors: &BTreeMap<String, Vec<f64>>,
        name: String,
        expected: usize,
    ) -> Result<&[f64], LoraAdapterError> {
        match adapter_tensors.get(&name) {
            None => Err(LoraAdapterError::AdapterTensorMissing { name }),
            Some(values) if values.len() == expected => Ok(values),
            Some(values) => Err(LoraAdapterError::AdapterTensorSizeMismatch {
                name,
                expected,
                actual: values.len(),
            }),
        }
    }
}

impl CheckpointTensorSchemas for LoraAdapterLayout {
    fn checked_consumed_tensor_schema(&self) -> Option<TensorSchema> {
        let rank = u64::from(self.rank.get());

        Some(TensorSchema {
            entries: self
                .targets
                .iter()
                .flat_map(|target| {
                    [
                        TensorSchemaEntry::new(
                            target.lora_a_tensor_name(),
                            vec![rank, target.input_features.get() as u64],
                            self.dtype,
                        ),
                        TensorSchemaEntry::new(
                            target.lora_b_tensor_name(),
                            vec![target.output_features.get() as u64, rank],
                            self.dtype,
                        ),
                    ]
                })
                .collect(),
        })
    }

    fn checked_ignored_tensor_schema(&self) -> Option<TensorSchema> {
        Some(TensorSchema {
            entries: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU16;
    use std::num::NonZeroUsize;

    use mist_dtype_f32::f32_dtype::F32Dtype;
    use mist_tensor_schema::checkpoint_tensor_schemas::CheckpointTensorSchemas;
    use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

    use super::LoraAdapterLayout;
    use crate::lora_adapter_error::LoraAdapterError;
    use crate::lora_target::LoraTarget;

    fn adapter() -> LoraAdapterLayout {
        LoraAdapterLayout {
            rank: NonZeroU16::MIN.saturating_add(1),
            alpha: 4.0,
            dtype: &F32Dtype,
            targets: vec![LoraTarget {
                adapter_module_name: "layers.0.proj".to_owned(),
                base_tensor_name: "model.layers.0.proj.weight".to_owned(),
                input_features: NonZeroUsize::MIN.saturating_add(2),
                output_features: NonZeroUsize::MIN.saturating_add(1),
            }],
        }
    }

    fn base_tensors() -> BTreeMap<String, Vec<f64>> {
        BTreeMap::from([(
            "model.layers.0.proj.weight".to_owned(),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )])
    }

    fn adapter_tensors() -> BTreeMap<String, Vec<f64>> {
        BTreeMap::from([
            (
                "layers.0.proj.lora_A.weight".to_owned(),
                vec![1.0, 0.0, 2.0, 0.0, 1.0, 0.0],
            ),
            (
                "layers.0.proj.lora_B.weight".to_owned(),
                vec![1.0, 1.0, 0.0, 2.0],
            ),
        ])
    }

    #[test]
    fn merge_adds_the_scaled_product_of_both_projections() {
        let mut base_tensors = base_tensors();

        adapter()
            .merge_into(&mut base_tensors, &adapter_tensors())
            .unwrap();

        assert_eq!(
            base_tensors,
            BTreeMap::from([(
                "model.layers.0.proj.weight".to_owned(),
                vec![3.0, 4.0, 7.0, 4.0, 9.0, 6.0]
            )])
        );
    }

    #[test]
    fn consumed_schema_lists_both_projections_of_every_target() {
        assert_eq!(
            adapter()
                .checked_consumed_tensor_schema()
                .unwrap()
                .entries
                .into_iter()
                .map(|TensorSchemaEntry { name, shape, .. }| [name, format!("{shape:?}")])
                .collect::<Vec<[String; 2]>>(),
            vec![
                [
                    "layers.0.proj.lora_A.weight".to_owned(),
                    "[2, 3]".to_owned()
                ],
                [
                    "layers.0.proj.lora_B.weight".to_owned(),
                    "[2, 2]".to_owned()
                ],
            ]
        );
    }

    #[test]
    fn adapter_ignores_no_tensor() {
        assert!(
            adapter()
                .checked_ignored_tensor_schema()
                .unwrap()
                .entries
                .is_empty()
        );
    }

    #[test]
    fn missing_adapter_tensor_is_reported() {
        assert!(matches!(
            adapter().merge_into(&mut base_tensors(), &BTreeMap::new()),
            Err(LoraAdapterError::AdapterTensorMissing { name }) if name == "layers.0.proj.lora_A.weight"
        ));
    }

    #[test]
    fn adapter_tensor_of_another_size_is_reported() {
        let mut adapter_tensors = adapter_tensors();

        adapter_tensors.insert("layers.0.proj.lora_B.weight".to_owned(), vec![1.0]);

        assert!(matches!(
            adapter().merge_into(&mut base_tensors(), &adapter_tensors),
            Err(LoraAdapterError::AdapterTensorSizeMismatch { name, expected: 4, actual: 1 })
                if name == "layers.0.proj.lora_B.weight"
        ));
    }

    #[test]
    fn missing_base_tensor_is_reported() {
        assert!(matches!(
            adapter().merge_into(&mut BTreeMap::new(), &adapter_tensors()),
            Err(LoraAdapterError::BaseTensorMissing { name }) if name == "model.layers.0.proj.weight"
        ));
    }

    #[test]
    fn base_tensor_of_another_size_is_reported() {
        assert!(matches!(
            adapter().merge_into(
                &mut BTreeMap::from([("model.layers.0.proj.weight".to_owned(), vec![1.0])]),
                &adapter_tensors()
            ),
            Err(LoraAdapterError::BaseTensorSizeMismatch { name, expected: 6, actual: 1 })
                if name == "model.layers.0.proj.weight"
        ));
    }
}
