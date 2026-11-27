use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;

#[test]
fn delta_net_query_key_value_rows_split_into_contiguous_ranges() {
    let layout = CudaMemoryLayout::new(
        &tiny_qwen3_5_decoder_layout().unwrap(),
        tiny_step_capacity(),
        tiny_tokens_per_kv_page(),
        CudaLogitReadout::Enabled,
        &CudaHiddenStateReadout::FinalHiddenStates,
        tiny_cache_capacity(),
        0,
    )
    .unwrap();
    let split = |tensor_name: &str, row_width: u32, device_format| {
        [[0, 4], [4, 4], [8, 8]].map(|[first_row, row_count]| WeightUploadSource::TensorRows {
            tensor_name: tensor_name.to_owned(),
            row_width: NonZeroU32::new(row_width).unwrap(),
            row_ranges: vec![RowRange {
                first_row,
                row_count,
            }],
            device_format,
        })
    };
    let projection = "model.language_model.layers.0.linear_attn.in_proj_qkv.weight";
    let convolution = "model.language_model.layers.0.linear_attn.conv1d.weight";

    assert_eq!(
        [
            tensor_row_sources(&layout, projection),
            tensor_row_sources(&layout, convolution),
        ],
        [
            split(projection, 8, DeviceWeightFormat::Bf16).to_vec(),
            split(convolution, 4, DeviceWeightFormat::F64).to_vec(),
        ]
    );
}
