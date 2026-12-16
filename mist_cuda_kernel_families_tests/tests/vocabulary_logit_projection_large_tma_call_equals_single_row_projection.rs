use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::dense_projection_kernels_error::DenseProjectionKernelsError;
use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::vocabulary_logit_projection::VocabularyLogitProjection;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

#[test]
fn vocabulary_logit_projection_large_tma_call_equals_single_row_short_tile_projection() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let stream = CudaStream::new(kernels.device()).unwrap();
    let memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let rows = NonZeroU32::new(128).unwrap();
    let single_row = NonZeroU32::MIN;
    let in_cols = NonZeroU32::new(2_048).unwrap();
    let out_cols = NonZeroU32::new(16_384).unwrap();
    let mut generator = SplitMix64::new(91);
    let input_f32: Vec<f32> = (0..(rows.get() as usize) * (in_cols.get() as usize))
        .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
        .collect();
    let weight_f32: Vec<f32> = (0..(out_cols.get() as usize) * (in_cols.get() as usize))
        .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
        .collect();
    let input_bytes = Bf16Dtype.encode_from_f32(&input_f32);
    let weight_bytes = Bf16Dtype.encode_from_f32(&weight_f32);

    let d_input = memory.uploaded(&input_bytes).unwrap();
    let d_weight = memory.uploaded(&weight_bytes).unwrap();
    let d_large_out = memory
        .allocated((rows.get() as usize) * (out_cols.get() as usize) * size_of::<f32>())
        .unwrap();
    let d_single_out = memory
        .allocated((out_cols.get() as usize) * size_of::<f32>())
        .unwrap();

    kernels
        .dense_projection()
        .enqueue_vocabulary_logit_projection_on_stream(
            kernels.device(),
            &stream,
            &VocabularyLogitProjection::full_rows(LinearRows {
                input_rows: *d_input,
                weight: *d_weight,
                row_count: rows,
                input_column_count: in_cols,
                output_column_count: out_cols,
                output_rows: *d_large_out,
            }),
        )
        .unwrap();
    kernels
        .dense_projection()
        .enqueue_vocabulary_logit_projection_on_stream(
            kernels.device(),
            &stream,
            &VocabularyLogitProjection::full_rows(LinearRows {
                input_rows: d_input
                    .region
                    .sub_region(0, (in_cols.get() as usize) * size_of::<u16>())
                    .unwrap(),
                weight: *d_weight,
                row_count: single_row,
                input_column_count: in_cols,
                output_column_count: out_cols,
                output_rows: *d_single_out,
            }),
        )
        .unwrap();
    stream.synchronize(kernels.device()).unwrap();

    let large_out = memory.downloaded_u32s(&d_large_out).unwrap();
    let single_out = memory.downloaded_u32s(&d_single_out).unwrap();
    assert_eq!(
        large_out.get(..out_cols.get() as usize).unwrap(),
        single_out
    );

    stream.destroy(kernels.device()).unwrap();
}

#[test]
fn vocabulary_logit_projection_column_slices_equal_full_projection_and_reject_out_of_stride() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let stream = CudaStream::new(kernels.device()).unwrap();
    let memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let rows = NonZeroU32::new(128).unwrap();
    let in_cols = NonZeroU32::new(2_048).unwrap();
    let out_cols = NonZeroU32::new(16_384).unwrap();
    let slice_cols = NonZeroU32::new(4_096).unwrap();
    let mut generator = SplitMix64::new(91);
    let input_f32: Vec<f32> = (0..(rows.get() as usize) * (in_cols.get() as usize))
        .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
        .collect();
    let weight_f32: Vec<f32> = (0..(out_cols.get() as usize) * (in_cols.get() as usize))
        .map(|_| generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive())
        .collect();
    let d_input = memory
        .uploaded(&Bf16Dtype.encode_from_f32(&input_f32))
        .unwrap();
    let d_weight = memory
        .uploaded(&Bf16Dtype.encode_from_f32(&weight_f32))
        .unwrap();
    let out_bytes = (rows.get() as usize) * (out_cols.get() as usize) * size_of::<f32>();
    let d_full_out = memory.allocated(out_bytes).unwrap();
    let d_sliced_out = memory.allocated(out_bytes).unwrap();

    kernels
        .dense_projection()
        .enqueue_vocabulary_logit_projection_on_stream(
            kernels.device(),
            &stream,
            &VocabularyLogitProjection::full_rows(LinearRows {
                input_rows: *d_input,
                weight: *d_weight,
                row_count: rows,
                input_column_count: in_cols,
                output_column_count: out_cols,
                output_rows: *d_full_out,
            }),
        )
        .unwrap();

    let slice_weight_bytes = (slice_cols.get() as usize)
        .saturating_mul(in_cols.get() as usize)
        .saturating_mul(size_of::<u16>());
    for slice_index in 0_u32..4 {
        let weight_slice = d_weight
            .region
            .sub_region(
                (slice_index as usize).saturating_mul(slice_weight_bytes),
                slice_weight_bytes,
            )
            .unwrap();
        kernels
            .dense_projection()
            .enqueue_vocabulary_logit_projection_on_stream(
                kernels.device(),
                &stream,
                &VocabularyLogitProjection {
                    rows: LinearRows {
                        input_rows: *d_input,
                        weight: weight_slice,
                        row_count: rows,
                        input_column_count: in_cols,
                        output_column_count: slice_cols,
                        output_rows: *d_sliced_out,
                    },
                    output_column_offset: slice_index.saturating_mul(slice_cols.get()),
                    output_row_stride: out_cols,
                },
            )
            .unwrap();
    }
    stream.synchronize(kernels.device()).unwrap();
    assert_eq!(
        memory.downloaded_u32s(&d_sliced_out).unwrap(),
        memory.downloaded_u32s(&d_full_out).unwrap()
    );

    let out_of_stride = kernels
        .dense_projection()
        .enqueue_vocabulary_logit_projection_on_stream(
            kernels.device(),
            &stream,
            &VocabularyLogitProjection {
                rows: LinearRows {
                    input_rows: *d_input,
                    weight: d_weight.region.sub_region(0, slice_weight_bytes).unwrap(),
                    row_count: rows,
                    input_column_count: in_cols,
                    output_column_count: slice_cols,
                    output_rows: *d_sliced_out,
                },
                output_column_offset: out_cols.get(),
                output_row_stride: out_cols,
            },
        );
    assert!(matches!(
        out_of_stride,
        Err(DenseProjectionKernelsError::VocabularyLogitSliceOutOfStride { .. })
    ));

    stream.destroy(kernels.device()).unwrap();
}
