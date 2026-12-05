use std::num::NonZeroU32;

use mist_backend_cuda_tests::tiny_calibration_qwen3_5_architecture::tiny_calibration_qwen3_5_architecture;
use mist_backend_cuda_tests::tiny_statistic_widths::TinyStatisticWidths;
use mist_backend_cuda_tests::tiny_statistics_of_two_runs::TinyStatisticsOfTwoRuns;
use mist_model_architecture_qwen3_5::qwen3_5_tensor_name::Qwen3_5TensorName;

#[test]
fn calibration_statistics_of_hybrid_layers_have_nonzero_input_grams_and_repeat_bit_for_bit() {
    let architecture = tiny_calibration_qwen3_5_architecture();
    let runs = TinyStatisticsOfTwoRuns::measured(
        &architecture,
        &Qwen3_5TensorName::EmbedTokens.checkpoint_name(&architecture.checkpoint_layout),
        TinyStatisticWidths {
            hidden: NonZeroU32::new(64).unwrap(),
            token_mixer_output_projection_input: NonZeroU32::new(64).unwrap(),
            down_projection_input: NonZeroU32::new(128).unwrap(),
        },
        architecture.layer_layout.layer_count,
    )
    .unwrap();

    assert!(
        runs.first_run
            .iter()
            .flat_map(|statistics| &statistics.input_grams)
            .all(|gram| gram.iter().any(|&byte| byte != 0))
            && runs.first_run == runs.second_run
    );
}
