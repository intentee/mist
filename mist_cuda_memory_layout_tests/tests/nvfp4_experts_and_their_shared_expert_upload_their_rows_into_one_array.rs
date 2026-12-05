use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::tensor_row_ranges::TensorRowRanges;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_model_architecture::model_architecture::ModelArchitecture;
use mist_model_architecture_qwen3_5_moe_tests::tiny_qwen3_5_moe_architecture::tiny_qwen3_5_moe_architecture;

#[test]
fn nvfp4_experts_and_their_shared_expert_upload_their_rows_into_one_array() {
    let expert_tensor_names: Vec<String> = (0..4)
        .map(|expert| format!("layers.0.mlp.experts.{expert}.down_proj.weight_packed"))
        .chain(["layers.0.mlp.shared_expert.down_proj.weight_packed".to_owned()])
        .collect();
    let layout = CudaMemoryLayout::new(
        &tiny_qwen3_5_moe_architecture()
            .checked_decoder_layout_and_tensor_schemas()
            .unwrap()
            .decoder_layout,
        tiny_step_capacity(),
        tiny_token_granularity(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    let expert_uploads: Vec<&WeightUpload> = layout
        .weight_uploads
        .iter()
        .filter(|WeightUpload { source, .. }| {
            matches!(
                source,
                WeightUploadSource::ConcatenatedTensorRows { tensor_row_ranges, .. }
                    if tensor_row_ranges.iter().map(|TensorRowRanges { tensor_name, .. }| tensor_name).eq(&expert_tensor_names)
            )
        })
        .collect();

    assert_eq!(
        expert_uploads
            .iter()
            .map(|WeightUpload { region, .. }| region.byte_count)
            .collect::<Vec<usize>>(),
        [5 * 128 * 64]
    );
    assert_eq!(
        expert_uploads
            .iter()
            .map(|WeightUpload { source, .. }| source.clone())
            .collect::<Vec<WeightUploadSource>>(),
        [WeightUploadSource::ConcatenatedTensorRows {
            tensor_row_ranges: expert_tensor_names
                .iter()
                .map(|tensor_name| TensorRowRanges {
                    tensor_name: tensor_name.clone(),
                    row_ranges: vec![RowRange {
                        first_row: 0,
                        row_count: 128,
                    }],
                })
                .collect(),
            row_width: NonZeroU32::new(64).unwrap(),
            device_format: DeviceWeightFormat::StoredBytes,
        }]
    );
}
