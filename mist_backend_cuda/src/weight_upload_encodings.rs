use std::collections::BTreeMap;
use std::collections::BTreeSet;

use mist_cuda_memory_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_nvfp4_token_quantization::nvfp4_input_global_scale::Nvfp4InputGlobalScale;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

use crate::cuda_backend_error::CudaBackendError;
use crate::encoded_weight_upload::encoded_weight_upload;

#[derive(Debug)]
struct WeightUploadEncoding {
    source: WeightUploadSource,
    region_byte_count: usize,
    bytes: Vec<u8>,
}

#[derive(Debug)]
pub struct WeightUploadEncodings {
    tensors_identical_in_every_loaded_checkpoint: BTreeSet<String>,
    reusable_encodings: Vec<WeightUploadEncoding>,
}

impl WeightUploadEncodings {
    #[must_use]
    pub const fn of_tensors_identical_in_every_loaded_checkpoint(
        tensors_identical_in_every_loaded_checkpoint: BTreeSet<String>,
    ) -> Self {
        Self {
            tensors_identical_in_every_loaded_checkpoint,
            reusable_encodings: Vec::new(),
        }
    }

    pub(crate) fn encoded(
        &mut self,
        source: &WeightUploadSource,
        region_byte_count: usize,
        checkpoint: &ValidatedSafetensorsCheckpoint,
        input_global_scale_by_its_tensor_name: &mut BTreeMap<String, Nvfp4InputGlobalScale>,
    ) -> Result<Vec<u8>, CudaBackendError> {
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

    use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
    use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;

    use super::WeightUploadEncodings;

    #[test]
    fn a_reusable_encoding_is_reused_only_for_a_region_of_its_size() {
        let mut encodings =
            WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new());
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
