#![cfg(feature = "cuda")]

use std::error::Error;

use mist_backend_qwen4_cuda_tests::reference_dimensions_of::reference_dimensions_of;
use mist_backend_qwen4_cuda_tests::synthetic_qwen4_checkpoint::SyntheticQwen4Checkpoint;
use mist_backend_qwen4_cuda_tests::tiny_qwen4_dimensions::tiny_qwen4_dimensions;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_qwen4_bf16_reference_fixture_builder::bf16_layer_streaming_evaluator::Bf16LayerStreamingEvaluator;
use mist_qwen4_checkpoint_schema::qwen4_checkpoint_precision::Qwen4CheckpointPrecision;
use mist_qwen4_f64_reference::qwen4_reference_model::Qwen4ReferenceModel;
use mist_qwen4_f64_reference::reference_weight_format::ReferenceWeightFormat;
use mist_qwen4_fidelity_metrics::fidelity_summary::FidelitySummary;
use mist_qwen4_fidelity_metrics::full_logit_comparison::FullLogitComparison;

#[test]
fn streaming_bf16_evaluator_matches_exact_f64_reference() -> Result<(), Box<dyn Error>> {
    let dims = tiny_qwen4_dimensions();
    let synthetic = SyntheticQwen4Checkpoint::build(
        &dims,
        Qwen4CheckpointPrecision::Bf16Reference,
        0xBF16_5712,
    )?;
    let reference = Qwen4ReferenceModel::load(
        &synthetic.checkpoint,
        reference_dimensions_of(&dims),
        ReferenceWeightFormat::Bf16,
    )?;

    let sequences = vec![
        vec![1_u32, 7, 13, 2, 19, 5],
        vec![4_u32, 9, 15, 3, 21, 8, 12, 6, 2],
    ];
    let device = CudaDevice::open_only_visible()?;
    let kernels = KernelFamilies::load(device)?;
    let evaluator = Bf16LayerStreamingEvaluator::new(&kernels, &synthetic.checkpoint, dims);
    let gpu_logits = evaluator.evaluate_last_token_logits(&sequences)?;
    let device = kernels.unload()?;
    device.close()?;
    CudaDevice::verify_only_visible_released()?;

    let mut observations = Vec::new();
    for (seq, gpu_row) in sequences.iter().zip(&gpu_logits) {
        let ref_rows = reference.forward_sequence_logits(seq)?;
        let ref_last = ref_rows.last().ok_or("missing reference last row")?;
        let gpu_f64: Vec<f64> = gpu_row.iter().map(|&val| f64::from(val)).collect();
        observations.push(FullLogitComparison::compute(ref_last, &gpu_f64)?);
    }

    let summary = FidelitySummary::from_observations(&observations)?;
    if summary.top_one_agreement_rate < 1.0 || summary.mean_kl_divergence >= 5e-4 {
        return Err(
            format!("streaming BF16 evaluator diverged from f64 reference: {summary:?}").into(),
        );
    }
    Ok(())
}
