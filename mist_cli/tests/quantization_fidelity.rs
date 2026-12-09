use mist_end_to_end_check_macro::model_trial;
use mist_model_variant_decision2_eos_0_8b_nvfp4::decision2_eos0_8b_nvfp4::Decision2Eos0_8bNvfp4;
use mist_model_variant_kev_27b::kev27b_nvfp4::Kev27bNvfp4;
use mist_quantization_fidelity::accuracy_difference_interval::AccuracyDifferenceInterval;
use mist_quantization_fidelity::quantization_fidelity::QuantizationFidelity;

#[model_trial(models = [Decision2Eos0_8bNvfp4, Kev27bNvfp4], fixture = QuantizationFidelity)]
fn quantized_decisions_keep_the_accuracy_of_the_published_weights(fidelity: &QuantizationFidelity) {
    let QuantizationFidelity {
        quantized_minus_reference_accuracy: AccuracyDifferenceInterval { lower, upper },
        ..
    } = *fidelity;

    assert!(lower <= 0.0 && 0.0 <= upper, "{fidelity:?}");
}

#[model_trial(models = [Decision2Eos0_8bNvfp4, Kev27bNvfp4], fixture = QuantizationFidelity)]
fn fidelity_is_measured_over_the_672_questions_of_the_expressible_evaluation_records(
    &QuantizationFidelity { question_count, .. }: &QuantizationFidelity,
) {
    assert_eq!(question_count, 672);
}
