use std::num::NonZeroU32;

use mist_backend_cuda::cuda_backend_error::CudaBackendError;
use mist_backend_cuda_tests::cuda_backend_tests_error::CudaBackendTestsError;
use mist_backend_cuda_tests::tiny_statistic_widths::TinyStatisticWidths;
use mist_cuda_forward_pass_builder::cuda_forward_pass_builder_error::CudaForwardPassBuilderError;
use mist_model_architecture_qwen3_5_tests::tiny_nvfp4_qwen3_5_architecture::tiny_nvfp4_qwen3_5_architecture;

#[test]
fn calibration_statistics_of_an_nvfp4_down_projection_input_are_rejected() {
    assert!(matches!(
        TinyStatisticWidths {
            hidden: NonZeroU32::new(64).unwrap(),
            token_mixer_output_projection_input: NonZeroU32::new(64).unwrap(),
            down_projection_input: NonZeroU32::new(64).unwrap(),
        }
        .statistics_backend_of_single_layer(&tiny_nvfp4_qwen3_5_architecture(), 3),
        Err(CudaBackendTestsError::BackendNotLoaded(
            CudaBackendError::ForwardPassNotBuilt(
                CudaForwardPassBuilderError::CalibrationStatisticsUnsupportedAtNvfp4DownProjectionInput
            )
        ))
    ));
}
