use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f32::f32_dtype::F32Dtype;

#[test]
fn router_logit_rows_equal_their_tensor_core_emulation() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    for row_count in [5, 20, 75] {
        let case = LinearRowsCase::seeded(
            &Bf16Dtype,
            &Bf16Dtype,
            NonZeroU32::new(row_count).unwrap(),
            NonZeroU32::new(1512).unwrap(),
            NonZeroU32::new(150).unwrap(),
        )
        .unwrap();

        assert_eq!(
            case.kernel_output_bytes(
                KernelCaseDeviceMemory {
                    device: kernels.device(),
                },
                &F32Dtype,
                |logit_rows| kernels
                    .dense_projection()
                    .router_logit_rows(kernels.device(), logit_rows)
                    .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun),
            )
            .unwrap(),
            F32Dtype.encode_from_f32(&case.tensor_core_dot_products().unwrap())
        );
    }
}
