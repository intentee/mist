use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_quantization_calibration_kernels::accumulate_upper_triangle_of_column_gram::AccumulateUpperTriangleOfColumnGram;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_split_mix64::split_mix64::SplitMix64;
use mist_synthetic_safetensors_shard::synthetic_value_source::SyntheticValueSource;

/// A chosen small width of two Gram tiles of 64 columns (`GRAM_TILE_COLUMNS` of `mist_cuda_quantization_calibration_kernels/build/quantization_calibration_kernel_cubins.rs`), so the upper triangle holds a tile off the diagonal beside the two on it.
const COLUMN_COUNT: usize = 128;

fn bf16_rows(generator: &mut SplitMix64, element_count: usize) -> Vec<u16> {
    (0..element_count)
        .map(|_| {
            Bf16Dtype::nearest_bits(
                generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive(),
            )
        })
        .collect()
}

fn upper_triangle(gram: &[f64]) -> Vec<u64> {
    gram.as_chunks::<COLUMN_COUNT>()
        .0
        .iter()
        .enumerate()
        .flat_map(|(row, gram_row)| gram_row.iter().skip(row).map(|value| value.to_bits()))
        .collect()
}

fn fused_upper_triangle(rows: &[u16]) -> Vec<f32> {
    rows.as_chunks::<COLUMN_COUNT>().0.iter().fold(
        vec![0.0_f32; COLUMN_COUNT * (COLUMN_COUNT + 1) / 2],
        |sums, token| {
            let row_values = token.iter().enumerate().flat_map(|(row, &bits)| {
                std::iter::repeat_n(
                    Bf16Dtype::value_of_bits(bits),
                    COLUMN_COUNT.saturating_sub(row),
                )
            });
            let column_values = (0..COLUMN_COUNT)
                .flat_map(|row| token.iter().skip(row))
                .map(|&bits| Bf16Dtype::value_of_bits(bits));

            sums.into_iter()
                .zip(row_values)
                .zip(column_values)
                .map(|((sum, row_value), column_value)| row_value.mul_add(column_value, sum))
                .collect()
        },
    )
}

#[test]
fn column_gram_adds_each_launch_fused_sum_into_the_f64_upper_triangle() {
    let mut generator = SplitMix64::new(23);
    let first_rows = bf16_rows(&mut generator, 21 * COLUMN_COUNT);
    let second_rows = bf16_rows(&mut generator, 7 * COLUMN_COUNT);
    let initial_gram: Vec<f64> = (0..COLUMN_COUNT * COLUMN_COUNT)
        .map(|_| f64::from(generator.next_uniform_f32_from_minus_one_inclusive_to_one_exclusive()))
        .collect();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let device = kernels.device();
    let gram_allocation = device.allocate_memory(initial_gram.len() * 8).unwrap();
    let mut gram_bytes = vec![0_u8; initial_gram.len() * 8];

    device
        .copy_to_device(
            &gram_allocation,
            0,
            &initial_gram
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    for rows in [&first_rows, &second_rows] {
        let row_bytes: Vec<u8> = rows.iter().copied().flat_map(u16::to_le_bytes).collect();
        let rows_allocation = device.allocate_memory(row_bytes.len()).unwrap();

        device
            .copy_to_device(&rows_allocation, 0, &row_bytes)
            .unwrap();
        kernels
            .quantization_calibration()
            .accumulate_upper_triangle_of_column_gram(
                kernels.device(),
                AccumulateUpperTriangleOfColumnGram {
                    rows: *rows_allocation,
                    row_count: NonZeroU32::new(u32::try_from(rows.len() / COLUMN_COUNT).unwrap())
                        .unwrap(),
                    column_count: NonZeroU32::new(u32::try_from(COLUMN_COUNT).unwrap()).unwrap(),
                    gram: *gram_allocation,
                },
            )
            .unwrap();
    }
    device
        .copy_from_device(&gram_allocation, 0, &mut gram_bytes)
        .unwrap();
    kernels.unload().unwrap();

    assert_eq!(
        upper_triangle(
            &gram_bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|bytes| f64::from_le_bytes(*bytes))
                .collect::<Vec<f64>>()
        ),
        upper_triangle(&initial_gram)
            .into_iter()
            .zip(fused_upper_triangle(&first_rows))
            .zip(fused_upper_triangle(&second_rows))
            .map(|((initial, first), second)| {
                (f64::from_bits(initial) + f64::from(first) + f64::from(second)).to_bits()
            })
            .collect::<Vec<u64>>()
    );
}
