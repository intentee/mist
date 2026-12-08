use std::collections::BTreeMap;
use std::collections::BTreeSet;

use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_weight_upload_encodings::weight_upload_encodings::WeightUploadEncodings;
use mist_weight_upload_encodings::weight_upload_encodings_error::WeightUploadEncodingsError;

#[test]
fn a_tensor_missing_from_the_checkpoint_is_rejected() {
    assert!(matches!(
        WeightUploadEncodings::of_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::DeltaRuleDecayRates {
                    a_log_tensor_name: "a_log".to_owned(),
                },
                8,
                &ValidatedSafetensorsCheckpoint {
                    tensors: BTreeMap::new(),
                },
                &mut BTreeMap::new(),
            ),
        Err(WeightUploadEncodingsError::WeightTensorMissing(
            SafetensorsCheckpointError::TensorNotDeclaredConsumed { name }
        )) if name == "a_log"
    ));
}
