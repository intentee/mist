use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::nvfp4_linear_rows_case::Nvfp4LinearRowsCase;

#[test]
fn nvfp4_linear_rows_scale_each_output_column_group_by_its_own_accumulator_scale() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    for row_count in [5, 40, 75] {
        let seeded = Nvfp4LinearRowsCase::seeded(
            NonZeroU32::new(row_count).unwrap(),
            NonZeroU32::new(1280).unwrap(),
            NonZeroU32::new(160).unwrap(),
        )
        .unwrap();
        let case = Nvfp4LinearRowsCase {
            accumulator_scales: [seeded.accumulator_scales.clone(), vec![0.375]].concat(),
            output_columns_per_accumulator_scale: NonZeroU32::new(80).unwrap(),
            ..seeded
        };

        assert_eq!(
            case.kernel_output_bytes(
                KernelCaseDeviceMemory {
                    device: kernels.device(),
                },
                &kernels,
            )
            .unwrap(),
            case.tensor_core_output_bytes().unwrap()
        );
    }
}
