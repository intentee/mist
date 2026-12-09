use mist_checkpoint_provenance_declaration::model_checkpoint::ModelCheckpoint;
use mist_checkpoint_provenance_declaration::quantized_model_checkpoint::QuantizedModelCheckpoint;
use mist_end_to_end_check_harness::provisioned_checkpoint::ProvisionedCheckpoint;
use mist_end_to_end_check_macro::model_trial;
use mist_model_variant::model_variant::ModelVariant;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_quantization_plan::layer_quantization_plan::LayerQuantizationPlan;
use mist_quantization_plan::projections_reading_one_input::ProjectionsReadingOneInput;
use mist_quantization_plan::quantization_plan::QuantizationPlan;

fn assert_quantized_and_copied_tensor_counts(
    variant: &dyn ModelVariant,
    expected_quantized_projection_count: usize,
    expected_copied_tensor_count: usize,
) {
    let counts = match variant.checkpoint() {
        ModelCheckpoint::Published(_) => None,
        ModelCheckpoint::Quantized(QuantizedModelCheckpoint {
            source_architecture,
            ..
        }) => Some(
            QuantizationPlan::of_architectures(source_architecture, variant.architecture()).map(
                |QuantizationPlan {
                     layers,
                     copied_tensors,
                     ..
                 }| {
                    [
                        layers
                            .iter()
                            .flat_map(
                                |LayerQuantizationPlan {
                                     token_mixer_input,
                                     token_mixer_output_projection_input,
                                     gate_and_up_projection_input,
                                     down_projection_input,
                                     ..
                                 }| {
                                    [
                                        token_mixer_input,
                                        token_mixer_output_projection_input,
                                        gate_and_up_projection_input,
                                        down_projection_input,
                                    ]
                                },
                            )
                            .map(|ProjectionsReadingOneInput { projections, .. }| projections.len())
                            .sum(),
                        copied_tensors.len(),
                    ]
                },
            ),
        ),
    };

    assert!(
        matches!(
            counts,
            Some(Ok([quantized, copied]))
                if quantized == expected_quantized_projection_count
                    && copied == expected_copied_tensor_count
        ),
        "{counts:?}"
    );
}

#[model_trial(models = [Decision2Eos0_8bNvfp4], fixture = Checkpoint)]
fn quantized_eos_plan_quantizes_every_projection_but_beta_and_decay_and_copies_the_rest(
    _provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_quantized_and_copied_tensor_counts(&Decision2Eos0_8bNvfp4::default(), 150, 170);
}

#[model_trial(models = [Kev27bNvfp4], fixture = Checkpoint)]
fn quantized_kev_27b_plan_quantizes_every_projection_but_beta_and_decay_and_copies_the_rest(
    _provisioned_checkpoint: &ProvisionedCheckpoint,
) {
    assert_quantized_and_copied_tensor_counts(&Kev27bNvfp4::default(), 400, 450);
}
