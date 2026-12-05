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
use mist_model_architecture_qwen3_tests::tiny_qwen3_architecture::tiny_qwen3_architecture;

#[test]
fn ungated_attention_query_rows_are_uploaded_whole() {
    let tensor_name = "layers.0.self_attn.q_proj.weight";

    assert_eq!(
        tensor_row_sources(
            &CudaMemoryLayout::new(
                &tiny_qwen3_architecture()
                    .checked_decoder_layout_and_tensor_schemas()
                    .unwrap()
                    .decoder_layout,
                tiny_step_capacity(),
                tiny_token_granularity(),
                CudaLogitReadout::Enabled,
                &CudaHiddenStateReadout::FinalHiddenStates,
                tiny_cache_capacity(),
                0
            )
            .unwrap(),
            tensor_name
        ),
        [WeightUploadSource::TensorRows {
            tensor_name: tensor_name.to_owned(),
            row_width: NonZeroU32::new(8).unwrap(),
            row_ranges: vec![RowRange {
                first_row: 0,
                row_count: 8
            }],
            device_format: DeviceWeightFormat::Bf16,
        }]
    );
}
