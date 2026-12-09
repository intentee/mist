use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernel_families_tests::output_segment_column_counts::OutputSegmentColumnCounts;
use mist_cuda_kernel_families_tests::split_output_linear_rows_case::SplitOutputLinearRowsCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn split_output_linear_rows_of_large_calls_project_each_segment_as_linear_rows_does() {
    let segment_column_counts = OutputSegmentColumnCounts {
        column_counts: [1024, 512, 256, 256]
            .map(|width| NonZeroU32::new(width).unwrap())
            .to_vec(),
    };
    let case = SplitOutputLinearRowsCase {
        projection: LinearRowsCase::seeded(
            &Bf16Dtype,
            &Bf16Dtype,
            NonZeroU32::new(1024).unwrap(),
            NonZeroU32::new(2048).unwrap(),
            segment_column_counts.output_column_count().unwrap(),
        )
        .unwrap(),
        segment_column_counts,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let bits_of = |segments: Vec<Vec<f64>>| {
        segments
            .iter()
            .map(|segment| segment.iter().map(|value| value.to_bits()).collect())
            .collect::<Vec<Vec<u64>>>()
    };

    assert_eq!(
        bits_of(
            case.split_output_rows(case_device_memory, &kernels)
                .unwrap()
        ),
        bits_of(
            case.each_segment_alone_output_rows(case_device_memory, &kernels)
                .unwrap()
        )
    );
}
