use std::num::NonZeroU32;

use mist_cuda_memory_layout::cuda_hidden_state_readout::CudaHiddenStateReadout;
use mist_cuda_memory_layout::cuda_logit_readout::CudaLogitReadout;
use mist_cuda_memory_layout::cuda_memory_layout::CudaMemoryLayout;
use mist_cuda_memory_layout::device_weight_format::DeviceWeightFormat;
use mist_cuda_memory_layout::row_range::RowRange;
use mist_cuda_memory_layout::weight_upload::WeightUpload;
use mist_cuda_memory_layout::weight_upload_source::WeightUploadSource;
use mist_cuda_memory_layout_tests::tensor_row_sources::tensor_row_sources;
use mist_cuda_memory_layout_tests::tiny_cache_capacity::tiny_cache_capacity;
use mist_cuda_memory_layout_tests::tiny_qwen3_5_decoder_layout::tiny_qwen3_5_decoder_layout;
use mist_cuda_memory_layout_tests::tiny_readout_program::tiny_readout_program;
use mist_cuda_memory_layout_tests::tiny_step_capacity::tiny_step_capacity;
use mist_cuda_memory_layout_tests::tiny_tokens_per_kv_page::tiny_tokens_per_kv_page;

fn rows(
    tensor_name: &str,
    row_width: u32,
    row_count: u32,
    device_format: DeviceWeightFormat,
) -> Vec<WeightUploadSource> {
    vec![WeightUploadSource::TensorRows {
        tensor_name: tensor_name.to_owned(),
        row_width: NonZeroU32::new(row_width).unwrap(),
        row_ranges: vec![RowRange {
            first_row: 0,
            row_count,
        }],
        device_format,
    }]
}

#[test]
fn readout_program_weights_are_uploaded_in_their_kernel_formats() {
    let decoder_layout = tiny_qwen3_5_decoder_layout().unwrap();
    let hidden_width = decoder_layout.embedding.width;
    let layout = CudaMemoryLayout::new(
        &decoder_layout,
        tiny_step_capacity(),
        tiny_tokens_per_kv_page(),
        CudaLogitReadout::Disabled,
        &CudaHiddenStateReadout::Program(tiny_readout_program(hidden_width).unwrap()),
        tiny_cache_capacity(),
        0,
    )
    .unwrap();

    assert_eq!(
        (
            [
                "head_norm.weight",
                "head_norm.bias",
                "projection.weight",
                "output.weight",
                "output.bias",
            ]
            .map(|tensor_name| tensor_row_sources(&layout, tensor_name)),
            layout
                .weight_uploads
                .iter()
                .filter(|WeightUpload { source, .. }| *source == WeightUploadSource::Zeros)
                .count(),
        ),
        (
            [
                rows(
                    "head_norm.weight",
                    1,
                    hidden_width.get(),
                    DeviceWeightFormat::F32
                ),
                rows(
                    "head_norm.bias",
                    1,
                    hidden_width.get(),
                    DeviceWeightFormat::F32
                ),
                rows(
                    "projection.weight",
                    hidden_width.get(),
                    2,
                    DeviceWeightFormat::Bf16
                ),
                rows("output.weight", 2, 3, DeviceWeightFormat::Bf16),
                rows("output.bias", 1, 3, DeviceWeightFormat::F32),
            ],
            1,
        )
    );
}
