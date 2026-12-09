use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_paged_attention_kernels::attention_head_normalization::AttentionHeadNormalization;
use mist_cuda_paged_attention_kernels::derive_rotary_cosines_and_sines::DeriveRotaryCosinesAndSines;
use mist_cuda_paged_attention_kernels::normalize_and_rotate_attention_heads::NormalizeAndRotateAttentionHeads;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_rotary_inverse_frequencies::rotary_inverse_frequencies::RotaryInverseFrequencies;

use crate::attention_head_rows::AttentionHeadRows;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;
use crate::normalized_and_rotated_attention_heads::NormalizedAndRotatedAttentionHeads;
use crate::rms_norm_rows_case::RmsNormRowsCase;
use crate::rotated_heads_reference::RotatedHeadsReference;

struct RotaryCosinesAndSines {
    cosines: CudaDeviceAllocation,
    sines: CudaDeviceAllocation,
}

struct UploadedAttentionHeadRows {
    heads: CudaDeviceAllocation,
    norm_scale: CudaDeviceAllocation,
    output: CudaDeviceAllocation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NormalizeAndRotateAttentionHeadsCase {
    pub query_heads: AttentionHeadRows,
    pub key_heads: AttentionHeadRows,
    pub positions: Vec<u32>,
    pub rotary_base: f64,
    pub head_column_count: NonZeroU32,
    pub rotated_pair_count: NonZeroU32,
}

impl NormalizeAndRotateAttentionHeadsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a token count or rotated dimension count that does not fit, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<NormalizedAndRotatedAttentionHeads, KernelFamiliesTestsError> {
        self.token_count().and_then(|token_count| {
            self.derived_rotary_cosines_and_sines(token_count, case_device_memory, kernels)
                .and_then(|RotaryCosinesAndSines { cosines, sines }| {
                    Self::uploaded_head_rows(&self.query_heads, case_device_memory).and_then(
                        |queries| {
                            Self::uploaded_head_rows(&self.key_heads, case_device_memory).and_then(
                                |keys| {
                                    kernels
                                        .paged_attention()
                                        .normalize_and_rotate_attention_heads(
                                            kernels.device(),
                                            NormalizeAndRotateAttentionHeads {
                                                query_heads: Self::head_normalization(
                                                    &self.query_heads,
                                                    &queries,
                                                ),
                                                key_heads: Self::head_normalization(
                                                    &self.key_heads,
                                                    &keys,
                                                ),
                                                rotary_cosines: *cosines,
                                                rotary_sines: *sines,
                                                token_count,
                                                head_column_count: self.head_column_count,
                                                rotated_pair_count: self.rotated_pair_count,
                                            },
                                        )
                                        .map_err(
                                            KernelFamiliesTestsError::PagedAttentionKernelNotRun,
                                        )
                                        .and_then(|()| {
                                            case_device_memory
                                                .downloaded(&queries.output, &Bf16Dtype)
                                                .and_then(|queries| {
                                                    case_device_memory
                                                        .downloaded(&keys.output, &Bf16Dtype)
                                                        .map(|keys| {
                                                            NormalizedAndRotatedAttentionHeads {
                                                                queries,
                                                                keys,
                                                            }
                                                        })
                                                })
                                        })
                                },
                            )
                        },
                    )
                })
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of a row count that does not fit, of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn rms_norm_rows_output(
        &self,
        AttentionHeadRows {
            heads,
            norm_scale,
            norm_epsilon,
            head_count,
        }: &AttentionHeadRows,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.token_count().and_then(|token_count| {
            token_count
                .checked_mul(*head_count)
                .ok_or(KernelFamiliesTestsError::TokenCountNotNonZeroU32)
                .and_then(|row_count| {
                    RmsNormRowsCase {
                        input_rows: heads.clone(),
                        scale: norm_scale.clone(),
                        epsilon: *norm_epsilon,
                        row_count,
                        column_count: self.head_column_count,
                    }
                    .kernel_output_rows(case_device_memory, kernels)
                })
        })
    }

    #[must_use]
    pub fn rotated_reference(
        &self,
        normalized_heads: &[f64],
        head_count: NonZeroU32,
    ) -> RotatedHeadsReference {
        RotatedHeadsReference {
            heads: normalized_heads.to_vec(),
            positions: self.positions.clone(),
            rotary_base: self.rotary_base,
            head_count,
            head_column_count: self.head_column_count,
            rotated_pair_count: self.rotated_pair_count,
        }
    }

    fn derived_rotary_cosines_and_sines(
        &self,
        token_count: NonZeroU32,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
    ) -> Result<RotaryCosinesAndSines, KernelFamiliesTestsError> {
        self.rotated_dimension_count()
            .and_then(|rotated_dimension_count| {
                case_device_memory
                    .uploaded(
                        &self
                            .positions
                            .iter()
                            .flat_map(|position| position.to_le_bytes())
                            .collect::<Vec<u8>>(),
                    )
                    .and_then(|positions| {
                        case_device_memory
                            .uploaded(
                                &RotaryInverseFrequencies::new(
                                    self.rotary_base,
                                    rotated_dimension_count,
                                )
                                .values
                                .iter()
                                .flat_map(|frequency| frequency.to_le_bytes())
                                .collect::<Vec<u8>>(),
                            )
                            .and_then(|inverse_frequencies| {
                                usize::try_from(self.rotated_pair_count.get())
                                    .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
                                    .map(|rotated_pair_count| {
                                        self.positions
                                            .len()
                                            .saturating_mul(rotated_pair_count)
                                            .saturating_mul(size_of::<f64>())
                                    })
                                    .and_then(|table_byte_count| {
                                        case_device_memory.allocated(table_byte_count).and_then(
                                            |cosines| {
                                                case_device_memory
                                                    .allocated(table_byte_count)
                                                    .and_then(|sines| {
                                                        kernels
                                                            .paged_attention()
                                                            .derive_rotary_cosines_and_sines(
                                                                kernels.device(),
                                                                DeriveRotaryCosinesAndSines {
                                                                    positions: *positions,
                                                                    inverse_frequencies:
                                                                        *inverse_frequencies,
                                                                    token_count,
                                                                    rotated_pair_count: self
                                                                        .rotated_pair_count,
                                                                    rotary_cosines: *cosines,
                                                                    rotary_sines: *sines,
                                                                },
                                                            )
                                                            .map_err(
                                                                KernelFamiliesTestsError::PagedAttentionKernelNotRun,
                                                            )
                                                            .map(|()| RotaryCosinesAndSines {
                                                                cosines,
                                                                sines,
                                                            })
                                                    })
                                            },
                                        )
                                    })
                            })
                    })
            })
    }

    fn head_normalization(
        AttentionHeadRows {
            norm_epsilon,
            head_count,
            ..
        }: &AttentionHeadRows,
        UploadedAttentionHeadRows {
            heads,
            norm_scale,
            output,
        }: &UploadedAttentionHeadRows,
    ) -> AttentionHeadNormalization {
        AttentionHeadNormalization {
            input_rows: **heads,
            scale: **norm_scale,
            epsilon: f64::from(*norm_epsilon),
            head_count: *head_count,
            output_rows: **output,
        }
    }

    fn rotated_dimension_count(&self) -> Result<u32, KernelFamiliesTestsError> {
        self.rotated_pair_count
            .get()
            .checked_mul(2)
            .ok_or(KernelFamiliesTestsError::RotatedDimensionCountOverflow)
    }

    fn token_count(&self) -> Result<NonZeroU32, KernelFamiliesTestsError> {
        u32::try_from(self.positions.len())
            .ok()
            .and_then(NonZeroU32::new)
            .ok_or(KernelFamiliesTestsError::TokenCountNotNonZeroU32)
    }

    fn uploaded_head_rows(
        AttentionHeadRows {
            heads, norm_scale, ..
        }: &AttentionHeadRows,
        case_device_memory: KernelCaseDeviceMemory<'_>,
    ) -> Result<UploadedAttentionHeadRows, KernelFamiliesTestsError> {
        let head_bytes = Bf16Dtype.encode_from_f32(heads);

        case_device_memory.uploaded(&head_bytes).and_then(|heads| {
            case_device_memory
                .uploaded(
                    &norm_scale
                        .iter()
                        .flat_map(|scale| scale.to_le_bytes())
                        .collect::<Vec<u8>>(),
                )
                .and_then(|norm_scale| {
                    case_device_memory
                        .allocated(head_bytes.len())
                        .map(|output| UploadedAttentionHeadRows {
                            heads,
                            norm_scale,
                            output,
                        })
                })
        })
    }
}
