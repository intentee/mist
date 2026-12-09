use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::fp8_e4m3_split_output_linear_rows_case::Fp8E4m3SplitOutputLinearRowsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_cuda_kernel_families_tests::output_segment_column_counts::OutputSegmentColumnCounts;
use mist_cuda_kernel_families_tests::paired_fp8_e4m3_and_bf16_projections_case::PairedFp8E4m3AndBf16ProjectionsCase;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;

#[test]
fn paired_fp8_e4m3_and_bf16_projections_equal_their_separate_launches_bit_for_bit() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let input_column_count = NonZeroU32::new(1520).unwrap();

    for row_count in [5, 40, 150].map(|row_count| NonZeroU32::new(row_count).unwrap()) {
        let case = PairedFp8E4m3AndBf16ProjectionsCase {
            fp8_e4m3: Fp8E4m3SplitOutputLinearRowsCase::seeded(
                row_count,
                input_column_count,
                OutputSegmentColumnCounts {
                    column_counts: [336, 208]
                        .map(|width| NonZeroU32::new(width).unwrap())
                        .to_vec(),
                },
            )
            .unwrap(),
            bf16: LinearRowsCase::seeded(
                &Bf16Dtype,
                &Bf16Dtype,
                row_count,
                input_column_count,
                NonZeroU32::new(96).unwrap(),
            )
            .unwrap(),
        };

        assert_eq!(
            case.output_rows_of_paired_launch(case_device_memory, &kernels)
                .unwrap()
                .bit_patterns(),
            case.output_rows_of_separate_launches(case_device_memory, &kernels)
                .unwrap()
                .bit_patterns()
        );
    }
}
