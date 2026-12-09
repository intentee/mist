use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_kernel_families_tests::linear_rows_case::LinearRowsCase;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_split_mix64::split_mix64::SplitMix64;

fn random_finite_bf16_values(seed: u64, count: u32) -> Vec<f32> {
    let mut generator = SplitMix64::new(seed);

    (0..count)
        .map(|_| {
            let [low, high, exponent, ..] = generator.next_u64().to_le_bytes();
            let biased_exponent = u32::from(exponent) % 178;
            let sign_and_fraction = (u32::from(high) & 0x80) << 8 | (u32::from(low) & 0x7f);

            f32::from_bits((sign_and_fraction | (biased_exponent << 7)) << 16)
        })
        .collect()
}

#[test]
fn linear_rows_of_random_finite_bf16_bit_patterns_equal_their_tensor_core_emulation() {
    let row_count = NonZeroU32::new(20).unwrap();
    let input_column_count = NonZeroU32::new(1512).unwrap();
    let output_column_count = NonZeroU32::new(1100).unwrap();
    let case = LinearRowsCase {
        input_rows: random_finite_bf16_values(1, row_count.get() * input_column_count.get()),
        input_dtype: &Bf16Dtype,
        weight: random_finite_bf16_values(2, output_column_count.get() * input_column_count.get()),
        weight_dtype: &Bf16Dtype,
        row_count,
        input_column_count,
        output_column_count,
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert_eq!(
        case.kernel_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &Bf16Dtype,
            |linear_rows| kernels
                .dense_projection()
                .linear_rows(kernels.device(), linear_rows)
                .map_err(KernelFamiliesTestsError::DenseProjectionKernelNotRun),
        )
        .unwrap()
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<u64>>(),
        Bf16Dtype
            .decode_to_f64(&Bf16Dtype.encode_from_f32(&case.tensor_core_dot_products().unwrap()))
            .unwrap()
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
