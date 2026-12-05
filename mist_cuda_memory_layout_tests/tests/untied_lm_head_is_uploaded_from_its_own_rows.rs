use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5::qwen3_5_architecture::Qwen3_5Architecture;
use mist_model_architecture_qwen3_5::qwen3_5_lm_head::Qwen3_5LmHead;
use mist_model_architecture_qwen3_5_tests::tiny_qwen3_5_architecture::tiny_qwen3_5_architecture;

#[test]
fn untied_lm_head_is_uploaded_from_its_own_rows() {
    let decoder_layout = Qwen3_5Architecture {
        lm_head: Qwen3_5LmHead::Untied,
        ..tiny_qwen3_5_architecture()
    }
    .checked_decoder_layout_and_tensor_schemas()
    .unwrap()
    .decoder_layout;

    assert_eq!(
        tensor_row_sources(
            &CudaMemoryLayout::new(
                &decoder_layout,
                tiny_step_capacity(),
                tiny_token_granularity(),
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                tiny_cache_capacity(),
                0
            )
            .unwrap(),
            "lm_head.weight"
        ),
        [WeightUploadSource::TensorRows {
            tensor_name: "lm_head.weight".to_owned(),
            row_width: NonZeroU32::new(8).unwrap(),
            row_ranges: vec![RowRange {
                first_row: 0,
                row_count: 32
            }],
            device_format: DeviceWeightFormat::Bf16,
        }]
    );
}
