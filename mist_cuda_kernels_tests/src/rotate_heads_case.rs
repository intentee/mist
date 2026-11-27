use std::num::NonZeroU32;

use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::rotate_heads::RotateHeads;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_reference_transformer::rotary_position_embedding::RotaryPositionEmbedding;
use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;

use crate::cuda_kernels_tests_error::CudaKernelsTestsError;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;

#[derive(Clone, Debug, PartialEq)]
pub struct RotateHeadsCase {
    pub heads: Vec<f32>,
    pub positions: Vec<u32>,
    pub base: f64,
    pub head_count: NonZeroU32,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}

impl RotateHeadsCase {
    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of a token count or rotated dimension count that does not fit, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_heads(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &CudaKernels,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        let position_bytes: Vec<u8> = self
            .positions
            .iter()
            .flat_map(|position| position.to_le_bytes())
            .collect();

        u32::try_from(self.positions.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(CudaKernelsTestsError::TokenCountNotNonZeroU32)
            .and_then(|token_count| {
                self.inverse_frequencies().and_then(|inverse_frequencies| {
                    case_device_memory
                        .uploaded(&Bf16Dtype.encode_from_f32(&self.heads))
                        .and_then(|heads| {
                            case_device_memory
                                .uploaded(&position_bytes)
                                .and_then(|positions| {
                                    case_device_memory
                                        .uploaded(
                                            &inverse_frequencies
                                                .iter()
                                                .flat_map(|frequency| frequency.to_le_bytes())
                                                .collect::<Vec<u8>>(),
                                        )
                                        .and_then(|inverse_frequencies| {
                                            kernels
                                                .rotate_heads(RotateHeads {
                                                    heads: *heads,
                                                    positions: *positions,
                                                    inverse_frequencies: *inverse_frequencies,
                                                    token_count,
                                                    head_count: self.head_count,
                                                    head_column_count: self.head_column_count,
                                                    rotated_pair_count: self.rotated_pair_count,
                                                })
                                                .map_err(CudaKernelsTestsError::KernelNotRun)
                                        })
                                        .and_then(|()| {
                                            case_device_memory.downloaded(&heads, &Bf16Dtype)
                                        })
                                })
                        })
                })
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of heads that are not a whole number of BF16 values or of dimensions that do not fit `usize`.
    pub fn reference_output_heads(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.rotated_dimension_count()
            .and_then(|rotated_dimension_count| {
                let embedding = RotaryPositionEmbedding::new(self.base, rotated_dimension_count);

                self.map_heads(|head, position| embedding.rotate(head, position))
            })
    }

    /// # Errors
    ///
    /// Returns the [`CudaKernelsTestsError`] of heads that are not a whole number of BF16 values or of dimensions that do not fit `usize`.
    pub fn sums_of_absolute_products(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.inverse_frequencies().and_then(|inverse_frequencies| {
            self.map_heads(|head, position| {
                let pair_count = inverse_frequencies.len();
                let first_halves = head.iter().take(pair_count);
                let second_halves = head.iter().skip(pair_count).take(pair_count);
                let factors: Vec<[f64; 2]> = inverse_frequencies
                    .iter()
                    .map(|inverse_frequency| {
                        let angle = f64::from(position) * inverse_frequency;
                        let angle_allowance = angle.abs() * f64::EPSILON;

                        [
                            angle.cos().abs() + angle_allowance,
                            angle.sin().abs() + angle_allowance,
                        ]
                    })
                    .collect();
                let rotated_first = first_halves
                    .clone()
                    .zip(second_halves.clone())
                    .zip(&factors)
                    .map(|((first, second), [cosine, sine])| {
                        first.abs().mul_add(*cosine, second.abs() * sine)
                    });
                let rotated_second: Vec<f64> = first_halves
                    .zip(second_halves)
                    .zip(&factors)
                    .map(|((first, second), [cosine, sine])| {
                        second.abs().mul_add(*cosine, first.abs() * sine)
                    })
                    .collect();

                rotated_first
                    .chain(rotated_second)
                    .chain(
                        head.iter()
                            .skip(pair_count.saturating_mul(2))
                            .map(|value| value.abs()),
                    )
                    .collect()
            })
        })
    }

    fn inverse_frequencies(&self) -> Result<Vec<f64>, CudaKernelsTestsError> {
        self.rotated_dimension_count()
            .map(|rotated_dimension_count| {
                RotaryInverseFrequencies::new(self.base, rotated_dimension_count).values
            })
    }

    fn map_heads(
        &self,
        head_values: impl Fn(&[f64], u32) -> Vec<f64>,
    ) -> Result<Vec<f64>, CudaKernelsTestsError> {
        usize::try_from(self.head_column_count.get())
            .and_then(|head_column_count| {
                usize::try_from(self.head_count.get())
                    .map(|head_count| [head_column_count, head_count])
            })
            .map_err(CudaKernelsTestsError::DimensionExceedsUsize)
            .and_then(|[head_column_count, head_count]| {
                Bf16Dtype
                    .decode_to_f64(&Bf16Dtype.encode_from_f32(&self.heads))
                    .ok_or(CudaKernelsTestsError::EncodedOperandByteCountNotDtypeMultiple)
                    .map(|heads| {
                        heads
                            .chunks(head_column_count.saturating_mul(head_count))
                            .zip(&self.positions)
                            .flat_map(|(token_heads, &position)| {
                                token_heads
                                    .chunks(head_column_count)
                                    .flat_map(|head| head_values(head, position))
                                    .collect::<Vec<f64>>()
                            })
                            .collect()
                    })
            })
    }

    fn rotated_dimension_count(&self) -> Result<u32, CudaKernelsTestsError> {
        self.rotated_pair_count
            .get()
            .checked_mul(2)
            .ok_or(CudaKernelsTestsError::RotatedDimensionCountOverflow)
    }
}
