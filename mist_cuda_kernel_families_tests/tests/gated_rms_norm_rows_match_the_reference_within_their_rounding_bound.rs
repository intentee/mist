use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::bf16_rounding::Bf16Rounding;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::rounding_error_bound::RoundingErrorBound;
use mist_cuda_normalization_kernels::gated_rms_norm_rows::GatedRmsNormRows;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_f64_transformer::gated_rms_norm::GatedRmsNorm;
use mist_f64_transformer::rms_norm::RmsNorm;

#[test]
fn gated_rms_norm_rows_match_the_reference_within_their_rounding_bound() {
    let column_count: u32 = 1500;
    let epsilon = 2.0_f32.powi(-20);
    let spread = |count: u32, multiplier: u32, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|index| {
                (f32::from(u16::try_from(index.wrapping_mul(multiplier) % 2001).unwrap()) / 1000.0
                    - 1.0)
                    * scale
            })
            .collect()
    };
    let rows = spread(4500, 7919, 1.0);
    let gates = spread(4500, 104_729, 6.0);
    let scale: Vec<f32> = (0_u16..1500)
        .map(|index| 1.0 + f32::from(index % 7) / 8.0)
        .collect();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let case_device_memory = KernelCaseDeviceMemory { device };
    let row_bytes = Bf16Dtype.encode_from_f32(&rows);
    let input_rows = case_device_memory.uploaded(&row_bytes).unwrap();
    let gate_rows = case_device_memory
        .uploaded(&Bf16Dtype.encode_from_f32(&gates))
        .unwrap();
    let scale_values = case_device_memory
        .uploaded(
            &scale
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let output_rows = case_device_memory.allocated(row_bytes.len()).unwrap();

    kernels
        .normalization()
        .gated_rms_norm_rows(
            kernels.device(),
            GatedRmsNormRows {
                input_rows: *input_rows,
                gate_rows: *gate_rows,
                scale: *scale_values,
                epsilon: f64::from(epsilon),
                token_count: NonZeroU32::MIN,
                heads_per_token: NonZeroU32::new(3).unwrap(),
                column_count: NonZeroU32::new(column_count).unwrap(),
                output_rows: *output_rows,
            },
        )
        .unwrap();

    let kernel_output = case_device_memory
        .downloaded(&output_rows, &Bf16Dtype)
        .unwrap();
    let norm = GatedRmsNorm {
        norm: RmsNorm {
            weight: scale.iter().map(|&value| f64::from(value)).collect(),
            epsilon: f64::from(epsilon),
        },
    };
    let reference_output: Vec<f64> = Bf16Rounding::rounded_values(&rows)
        .unwrap()
        .as_chunks::<1500>()
        .0
        .iter()
        .zip(
            Bf16Rounding::rounded_values(&gates)
                .unwrap()
                .as_chunks::<1500>()
                .0
                .iter(),
        )
        .flat_map(|(row, gate)| norm.normalize(row, gate))
        .collect();
    let tolerance = RoundingErrorBound {
        rounded_operation_count: column_count + 16,
    }
    .bf16_result_relative_tolerance();

    assert_eq!(
        kernel_output
            .iter()
            .zip(&reference_output)
            .enumerate()
            .filter(|(_, (kernel_value, reference_value))| {
                (*kernel_value - *reference_value).abs() > tolerance * reference_value.abs()
            })
            .map(|(index, _)| index)
            .collect::<Vec<usize>>(),
        Vec::<usize>::new()
    );
}
