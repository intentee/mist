use std::num::NonZeroU32;

use mist_cuda_dense_projection_kernels::linear_rows::LinearRows;
use mist_cuda_dense_projection_kernels::vocabulary_logit_projection::VocabularyLogitProjection;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

#[test]
fn nvfp4_logit_rows_equal_their_tensor_core_emulation() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    for (row_count, input_columns) in [(5, 1280), (20, 1280), (75, 1280), (75, 1152)] {
        let case = Nvfp4LinearRowsCase::seeded(
            NonZeroU32::new(row_count).unwrap(),
            NonZeroU32::new(input_columns).unwrap(),
            NonZeroU32::new(150).unwrap(),
        )
        .unwrap();

        assert_eq!(
            case.kernel_logit_output_bytes(memory, &kernels).unwrap(),
            case.tensor_core_logit_output_bytes().unwrap()
        );
    }
}

#[test]
fn vocabulary_logit_projection_large_tma_call_equals_row_grid_projection() {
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
            &VocabularyLogitProjection {
                rows: LinearRows {
                    input_rows: *d_input,
                    weight: *d_weight,
                    row_count: rows,
                    input_column_count: in_cols,
                    output_column_count: out_cols,
                    output_rows: *d_large_out,
                },
            },
        )
        .unwrap();
    kernels
        .dense_projection()
        .enqueue_vocabulary_logit_projection_on_stream(
            kernels.device(),
            &stream,
            &VocabularyLogitProjection {
                rows: LinearRows {
                    input_rows: d_input
                        .region
                        .sub_region(0, (in_cols.get() as usize) * size_of::<u16>())
                        .unwrap(),
                    weight: *d_weight,
                    row_count: single_row,
                    input_column_count: in_cols,
                    output_column_count: out_cols,
                    output_rows: *d_single_out,
                },
            },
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
