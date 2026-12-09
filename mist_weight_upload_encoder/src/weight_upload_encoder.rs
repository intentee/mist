use std::collections::BTreeMap;
use std::collections::BTreeSet;

use mist_cuda_arena_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_nvfp4_activation_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::encoded_weight_upload::encoded_weight_upload;
use crate::weight_upload_encoder_error::WeightUploadEncoderError;

#[derive(Debug)]
struct WeightUploadEncoding {
    source: WeightUploadSource,
    region_byte_count: usize,
    bytes: Vec<u8>,
}

#[derive(Debug)]
pub struct WeightUploadEncoder {
    tensors_identical_in_every_loaded_checkpoint: BTreeSet<String>,
    reusable_encodings: Vec<WeightUploadEncoding>,
}

impl WeightUploadEncoder {
    #[must_use]
    pub const fn reusing_tensors_identical_in_every_loaded_checkpoint(
        tensors_identical_in_every_loaded_checkpoint: BTreeSet<String>,
    ) -> Self {
        Self {
            tensors_identical_in_every_loaded_checkpoint,
            reusable_encodings: Vec::new(),
        }
    }

    /// Encodes `source` for a region of `region_byte_count` bytes, reusing the bytes of an earlier encoding of the same source and size when every tensor it reads is identical in every loaded checkpoint, and records each NVFP4 input global scale it encodes in `input_global_scale_by_its_tensor_name` for the accumulator scales that divide by it.
    ///
    /// # Errors
    ///
    /// Returns the [`WeightUploadEncoderError`] of a tensor that is missing, unreadable or not decodable, of rows outside it, of values BF16 cannot hold exactly, or of NVFP4 input global scales that differ, are not positive and finite, or are not encoded before their accumulator scales.
    pub fn encoded(
        &mut self,
        source: &WeightUploadSource,
        region_byte_count: usize,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        input_global_scale_by_its_tensor_name: &mut BTreeMap<String, Nvfp4InputGlobalScale>,
    ) -> Result<Vec<u8>, WeightUploadEncoderError> {
        let reusable = self.reusable(source);

        match self.reusable_encodings.iter().find(
            |WeightUploadEncoding {
                 source: encoded_source,
                 region_byte_count: encoded_region_byte_count,
                 ..
             }| {
                reusable
                    && encoded_source == source
                    && *encoded_region_byte_count == region_byte_count
            },
        ) {
            Some(WeightUploadEncoding { bytes, .. }) => Ok(bytes.clone()),
            None => encoded_weight_upload(
                source,
                region_byte_count,
                checkpoint,
                input_global_scale_by_its_tensor_name,
            )
            .inspect(|bytes| {
                if reusable {
                    self.reusable_encodings.push(WeightUploadEncoding {
                        source: source.clone(),
                        region_byte_count,
                        bytes: bytes.clone(),
                    });
                }
            }),
        }
    }

    fn reusable(&self, source: &WeightUploadSource) -> bool {
        let identical = |tensor_name: &String| {
            self.tensors_identical_in_every_loaded_checkpoint
                .contains(tensor_name)
        };

        match source {
            WeightUploadSource::ConcatenatedTensorRows {
                tensor_row_ranges, ..
            } => tensor_row_ranges
                .iter()
                .all(|TensorRowRanges { tensor_name, .. }| identical(tensor_name)),
            WeightUploadSource::DeltaRuleDecayRates { a_log_tensor_name } => {
                identical(a_log_tensor_name)
            }
            WeightUploadSource::NormScales { tensor_name, .. }
            | WeightUploadSource::TensorRows { tensor_name, .. } => identical(tensor_name),
            WeightUploadSource::RotaryInverseFrequencies(_) | WeightUploadSource::Zeros => true,
            WeightUploadSource::Nvfp4InputGlobalScales { .. }
            | WeightUploadSource::Nvfp4AccumulatorScales { .. } => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::collections::BTreeSet;

    use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
    use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

    use super::WeightUploadEncoder;

    #[test]
    fn a_reusable_encoding_is_reused_only_for_a_region_of_its_size() {
        let mut encodings =
            WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(
                BTreeSet::new(),
            );
        let checkpoint = ValidatedSafetensorsCheckpoint {
            tensors: BTreeMap::new(),
        };

        assert_eq!(
            [4, 8].map(|region_byte_count| {
                encodings
                    .encoded(
                        &WeightUploadSource::Zeros,
                        region_byte_count,
                        &checkpoint,
                        &mut BTreeMap::new(),
                    )
                    .unwrap()
            }),
            [vec![0; 4], vec![0; 8]]
        );
    }
}
