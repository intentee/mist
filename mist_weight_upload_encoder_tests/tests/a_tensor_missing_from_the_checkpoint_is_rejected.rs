use std::collections::BTreeMap;
use std::collections::BTreeSet;

use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_safetensors_checkpoint::safetensors_checkpoint_error::SafetensorsCheckpointError;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;

#[test]
fn a_tensor_missing_from_the_checkpoint_is_rejected() {
    assert!(matches!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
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
        Err(WeightUploadEncoderError::WeightTensorMissing(
            SafetensorsCheckpointError::TensorNotDeclaredConsumed { name }
        )) if name == "a_log"
    ));
}
