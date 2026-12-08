use std::collections::BTreeMap;
use std::collections::BTreeSet;

use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_safetensors_checkpoint::validated_safetensors_checkpoint::ValidatedSafetensorsCheckpoint;
use mist_weight_upload_encoder::weight_upload_encoder::WeightUploadEncoder;
use mist_weight_upload_encoder::weight_upload_encoder_error::WeightUploadEncoderError;

#[test]
fn nvfp4_projections_sharing_an_input_without_any_input_global_scale_are_rejected() {
    assert!(matches!(
        WeightUploadEncoder::reusing_tensors_identical_in_every_loaded_checkpoint(BTreeSet::new())
            .encoded(
                &WeightUploadSource::Nvfp4InputGlobalScales {
                    projections_by_shared_input: vec![Vec::new()],
                },
                8,
                &ValidatedSafetensorsCheckpoint {
                    tensors: BTreeMap::new(),
                },
                &mut BTreeMap::new(),
            ),
        Err(WeightUploadEncoderError::Nvfp4InputGlobalScaleAbsent { tensor_names })
            if tensor_names.is_empty()
    ));
}
