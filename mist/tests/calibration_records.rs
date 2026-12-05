use mist_huggingface_checkpoint_pin::checkpoint_file_role::CheckpointFileRole;
use mist_kev_suite_records::expressible_labelled_requests_in_file::expressible_labelled_requests_in_file;
use mist_model_trials::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_model_trials_macros::model_trial;
use mist_model_variant_decision2_eos_0_8b::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn pinned_calibration_records_parse_into_1729_expressible_requests(
    ProvisionedCheckpoint { file_paths, .. }: &ProvisionedCheckpoint,
) {
    let expressible_record_count = file_paths
        .single_path_for_role(CheckpointFileRole::CalibrationRecords)
        .map(|path| expressible_labelled_requests_in_file(&path).map(|records| records.len()));

    assert!(
        matches!(expressible_record_count, Ok(Ok(1_729))),
        "{expressible_record_count:?}"
    );
}
