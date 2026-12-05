use std::num::NonZeroU32;

use mist_backend_cuda_tests::tiny_calibration_qwen3_architecture::tiny_calibration_qwen3_architecture;
use mist_backend_cuda_tests::tiny_statistic_widths::TinyStatisticWidths;
use mist_backend_cuda_tests::tiny_statistics_of_two_runs::TinyStatisticsOfTwoRuns;
use mist_model_architecture_qwen3::qwen3_tensor_name::Qwen3TensorName;

#[test]
fn calibration_statistics_of_full_attention_layers_have_nonzero_input_grams_and_repeat_bit_for_bit()
{
    let architecture = tiny_calibration_qwen3_architecture();
    let runs = TinyStatisticsOfTwoRuns::measured(
        &architecture,
        &Qwen3TensorName::EmbedTokens.checkpoint_name(),
        TinyStatisticWidths {
            hidden: NonZeroU32::new(64).unwrap(),
            token_mixer_output_projection_input: NonZeroU32::new(64).unwrap(),
            down_projection_input: NonZeroU32::new(128).unwrap(),
        },
        architecture.layer_count,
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
