use std::iter;

use serde_json::Map;
use serde_json::Value;

use mist_dtype::safetensors_dtype::SafetensorsDtype;
use mist_safetensors_checkpoint::safetensors_tensor_entry::SafetensorsTensorEntry;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

use crate::safetensors_shard_contents::SafetensorsShardContents;
use crate::synthetic_safetensors_shard_error::SyntheticSafetensorsShardError;
use crate::synthetic_value_source::SyntheticValueSource;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SyntheticSafetensorsShard {
    pub seed: u64,
}

impl SyntheticSafetensorsShard {
    /// # Errors
    ///
    /// Returns the [`SyntheticSafetensorsShardError`] of consumed or ignored tensors whose sizes do not fit in 64 bits or in memory.
    pub fn generate_contents(
        self,
        ConsumedAndIgnoredTensorSchemas { consumed, ignored }: &ConsumedAndIgnoredTensorSchemas,
    ) -> Result<SafetensorsShardContents, SyntheticSafetensorsShardError> {
        let mut generator = SplitMix64::new(self.seed);
        let mut header = Map::new();
        let mut data = Vec::new();

        ignored
            .entries
            .iter()
            .chain(&consumed.entries)
            .try_for_each(|schema_entry| {
                Self::append_tensor(&mut generator, &mut header, &mut data, schema_entry.clone())
            })?;

        Ok(SafetensorsShardContents { header, data })
    }

    fn append_tensor(
        generator: &mut SplitMix64,
        header: &mut Map<String, Value>,
        data: &mut Vec<u8>,
        schema_entry: TensorSchemaEntry,
    ) -> Result<(), SyntheticSafetensorsShardError> {
        let element_count = schema_entry.checked_element_count().ok_or_else(|| {
            SyntheticSafetensorsShardError::TensorElementCountOverflow {
                name: schema_entry.name.clone(),
            }
        })?;
        let element_count = usize::try_from(element_count)
            .map_err(SyntheticSafetensorsShardError::ElementCountExceedsUsize)?;
        let bytes = match schema_entry.dtype.safetensors_dtype() {
            SafetensorsDtype::Bf16 | SafetensorsDtype::F32 | SafetensorsDtype::F8E4m3 => {
                let values: Vec<f32> = iter::repeat_with(|| {
                    generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive()
                })
                .take(element_count)
                .collect();

                schema_entry.dtype.encode_from_f32(&values)
            }
            SafetensorsDtype::U8 | SafetensorsDtype::I64 => {
                let byte_count =
                    usize::try_from(schema_entry.checked_storage_bytes().ok_or_else(|| {
                        SyntheticSafetensorsShardError::TensorElementCountOverflow {
                            name: schema_entry.name.clone(),
                        }
                    })?)
                    .map_err(SyntheticSafetensorsShardError::ElementCountExceedsUsize)?;

                iter::repeat_with(|| generator.next_byte())
                    .take(byte_count)
                    .collect()
            }
        };
        let begin = u64::try_from(data.len())
            .map_err(SyntheticSafetensorsShardError::ByteCountExceedsU64)?;
        let byte_length = u64::try_from(bytes.len())
            .map_err(SyntheticSafetensorsShardError::ByteCountExceedsU64)?;
        let end = begin.checked_add(byte_length).ok_or_else(|| {
            SyntheticSafetensorsShardError::TensorDataOffsetOverflow {
                name: schema_entry.name.clone(),
            }
        })?;
        let TensorSchemaEntry { name, shape, dtype } = schema_entry;
        let entry = serde_json::to_value(SafetensorsTensorEntry {
            dtype: dtype.safetensors_dtype().tag().to_owned(),
            shape,
            data_offsets: [begin, end],
        })
        .map_err(SyntheticSafetensorsShardError::TensorEntrySerializationFailed)?;

        data.extend(bytes);
        header.insert(name, entry);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
    use mist_tensor_schema::consumed_and_ignored_tensor_schemas::ConsumedAndIgnoredTensorSchemas;
    use mist_tensor_schema::tensor_schema::TensorSchema;
    use mist_tensor_schema::tensor_schema_entry::TensorSchemaEntry;

    use super::SyntheticSafetensorsShard;

    #[test]
    fn same_seed_generates_identical_contents() {
        let tensor_schemas = ConsumedAndIgnoredTensorSchemas {
            consumed: TensorSchema {
                entries: vec![TensorSchemaEntry::new(
                    "weight".to_owned(),
                    vec![4, 4],
                    &Bf16Dtype,
                )],
            },
            ignored: TensorSchema {
                entries: vec![TensorSchemaEntry::new(
                    "ignored".to_owned(),
                    vec![2, 2],
                    &Bf16Dtype,
                )],
            },
        };
        let shard = SyntheticSafetensorsShard { seed: 9 };

        assert_eq!(
            shard.generate_contents(&tensor_schemas).unwrap(),
            shard.generate_contents(&tensor_schemas).unwrap()
        );
    }
}
