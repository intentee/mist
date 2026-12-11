use std::num::NonZeroU32;

use mist_cuda_arena_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_arena_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_arena_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_arena_layout::row_range::RowRange;
use mist_cuda_arena_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_arena_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_arena_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_arena_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_arena_layout_tests::tiny_token_granularity::tiny_token_granularity;
use mist_decoder_layout_fixtures::tiny_full_attention_decoder::tiny_full_attention_decoder;

#[test]
fn ungated_attention_query_rows_are_uploaded_whole() {
    let tensor_name = "model.language_model.layers.0.self_attn.q_proj.weight";

    assert_eq!(
        tensor_row_sources(
            &CudaMemoryLayout::new(
                &tiny_full_attention_decoder()
                    .decoder_layout_and_tensor_schemas()
                    .unwrap()
                    .decoder_layout,
                tiny_step_capacity(),
                tiny_token_granularity(),
                CudaLogitReadout::Enabled,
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
