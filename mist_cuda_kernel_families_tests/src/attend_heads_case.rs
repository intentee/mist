use std::num::NonZeroU32;

use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_driver_api::cuda_device_allocation::CudaDeviceAllocation;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_paged_attention_kernels::attend_heads::AttendHeads;
use mist_cuda_paged_attention_kernels::kv_cache_element::KvCacheElement;
use mist_cuda_paged_attention_kernels::kv_cells::KvCells;
use mist_cuda_paged_attention_kernels::static_kv_cache_scales::StaticKvCacheScales;
use mist_cuda_paged_attention_kernels::token_key_ranges::TokenKeyRanges;
use mist_dtype::dtype::Dtype;
use mist_dtype_bf16::bf16_dtype::Bf16Dtype;
use mist_dtype_f8_e4m3::f8_e4m3_dtype::F8E4m3Dtype;
use mist_f64_transformer::scaled_dot_product_attention::ScaledDotProductAttention;

use crate::attend_heads_case_dimensions::AttendHeadsCaseDimensions;
use crate::attend_heads_case_key_split_buffers::AttendHeadsCaseKeySplitBuffers;
use crate::attend_heads_case_key_splitting::AttendHeadsCaseKeySplitting;
use crate::bf16_rounding::Bf16Rounding;
use crate::fp8_e4m3_kv_scale_values::Fp8E4m3KvScaleValues;
use crate::kernel_case_device_memory::KernelCaseDeviceMemory;
use crate::kernel_families_tests_error::KernelFamiliesTestsError;

#[derive(Clone, Debug, PartialEq)]
pub struct AttendHeadsCase {
    pub queries: Vec<f32>,
    pub key_cells: Vec<f32>,
    pub value_cells: Vec<f32>,
    pub page_table: Vec<u32>,
    pub token_page_table_offsets: Vec<u32>,
    pub token_positions: Vec<u32>,
    pub query_tiles: Vec<AttentionQueryTile>,
    pub token_count: NonZeroU32,
    pub cell_count: NonZeroU32,
    pub page_table_entry_count: NonZeroU32,
    pub tokens_per_page: NonZeroU32,
    pub query_head_count: NonZeroU32,
    pub key_value_head_count: NonZeroU32,
    pub head_dimension: NonZeroU32,
    pub scale: f64,
}

impl AttendHeadsCase {
    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_heads(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        key_splitting: AttendHeadsCaseKeySplitting,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.kernel_output_heads_over_cells(
            case_device_memory,
            kernels,
            [
                Bf16Dtype.encode_from_f32(&self.key_cells),
                Bf16Dtype.encode_from_f32(&self.value_cells),
            ],
            KvCacheElement::Bf16,
            key_splitting,
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of device memory that cannot be allocated, written or read, or of a kernel that does not run.
    pub fn kernel_output_heads_over_fp8_e4m3_cells(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        scales: Fp8E4m3KvScaleValues,
        key_splitting: AttendHeadsCaseKeySplitting,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let Fp8E4m3KvScaleValues {
            key_scale,
            value_scale,
        } = scales;
        let key_scale_allocation = case_device_memory.uploaded(&key_scale.to_le_bytes())?;
        let value_scale_allocation = case_device_memory.uploaded(&value_scale.to_le_bytes())?;

        self.kernel_output_heads_over_cells(
            case_device_memory,
            kernels,
            [
                Self::fp8_e4m3_codes(&self.key_cells, key_scale),
                Self::fp8_e4m3_codes(&self.value_cells, value_scale),
            ],
            KvCacheElement::Fp8E4m3(StaticKvCacheScales {
                key_scale: *key_scale_allocation,
                value_scale: *value_scale_allocation,
            }),
            key_splitting,
        )
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that are not whole BF16 values, of dimensions that do not fit `usize`, or of a page table or slot lookup past its data.
    pub fn reference_output_heads(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.map_query_heads(ScaledDotProductAttention::attend)
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of operands that are not whole BF16 values, of dimensions that do not fit `usize`, or of a page table or slot lookup past its data.
    pub fn sums_of_absolute_weighted_values(&self) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        self.map_query_heads(|attention, query, keys, values| {
            let absolute_values: Vec<Vec<f64>> = values
                .iter()
                .map(|value| value.iter().map(|element| element.abs()).collect())
                .collect();

            attention.attend(query, keys, &absolute_values)
        })
    }

    /// # Errors
    ///
    /// Returns the [`KernelFamiliesTestsError`] of codes that do not decode.
    pub fn with_cells_dequantized_from_fp8_e4m3(
        &self,
        scales: Fp8E4m3KvScaleValues,
    ) -> Result<Self, KernelFamiliesTestsError> {
        let Fp8E4m3KvScaleValues {
            key_scale,
            value_scale,
        } = scales;
        let dequantized = |cells: &[f32], scale: f32| {
            F8E4m3Dtype
                .decode_to_f32(&Self::fp8_e4m3_codes(cells, scale))
                .map(|values| values.into_iter().map(|value| value * scale).collect())
                .ok_or(KernelFamiliesTestsError::EncodedOperandByteCountNotDtypeMultiple)
        };

        Ok(Self {
            key_cells: dequantized(&self.key_cells, key_scale)?,
            value_cells: dequantized(&self.value_cells, value_scale)?,
            ..self.clone()
        })
    }

    fn attend(
        &self,
        kernels: &KernelFamilies,
        element: KvCacheElement,
        key_split_buffers: &AttendHeadsCaseKeySplitBuffers,
        [
            queries,
            key_cells,
            value_cells,
            page_table,
            token_page_table_offsets,
            token_positions,
            query_tiles,
            output,
        ]: [&CudaDeviceAllocation; 8],
    ) -> Result<(), KernelFamiliesTestsError> {
        kernels
            .paged_attention()
            .attend_heads(
                kernels.device(),
                &AttendHeads {
                    queries: **queries,
                    query_head_count: self.query_head_count,
                    token_count: self.token_count,
                    query_tiles: **query_tiles,
                    query_tile_count: u32::try_from(self.query_tiles.len())
                        .ok()
                        .and_then(NonZeroU32::new)
                        .ok_or(KernelFamiliesTestsError::QueryTileCountNotNonZeroU32)?,
                    kv_cells: KvCells {
                        key_cells: **key_cells,
                        value_cells: **value_cells,
                        kv_page_count: NonZeroU32::new(
                            self.cell_count.get().div_ceil(self.tokens_per_page.get()),
                        )
                        .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
                        elements_per_kv_page: self
                            .tokens_per_page
                            .checked_mul(self.key_value_head_count)
                            .and_then(|page_cells| page_cells.checked_mul(self.head_dimension))
                            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)?,
                        tokens_per_page: self.tokens_per_page,
                        key_value_head_count: self.key_value_head_count,
                        head_dimension: self.head_dimension,
                        element,
                    },
                    token_key_ranges: TokenKeyRanges {
                        page_table: **page_table,
                        page_table_entry_count: self.page_table_entry_count,
                        token_page_table_offsets: **token_page_table_offsets,
                        token_positions: **token_positions,
                    },
                    scale: self.scale,
                    key_splits: key_split_buffers.key_splits(),
                    output: **output,
                },
            )
            .map_err(KernelFamiliesTestsError::PagedAttentionKernelNotRun)
    }

    fn fp8_e4m3_codes(cells: &[f32], scale: f32) -> Vec<u8> {
        cells
            .iter()
            .map(|&cell| F8E4m3Dtype::saturating_code_of(cell / scale))
            .collect()
    }

    fn kernel_output_heads_over_cells(
        &self,
        case_device_memory: KernelCaseDeviceMemory<'_>,
        kernels: &KernelFamilies,
        [key_cell_bytes, value_cell_bytes]: [Vec<u8>; 2],
        element: KvCacheElement,
        key_splitting: AttendHeadsCaseKeySplitting,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        let query_bytes = Bf16Dtype.encode_from_f32(&self.queries);
        let uploaded = |bytes: &[u8]| case_device_memory.uploaded(bytes);
        let key_split_buffers = AttendHeadsCaseKeySplitBuffers::new(
            case_device_memory,
            &self.token_positions,
            self.query_head_count,
            self.head_dimension,
            key_splitting,
        )?;

        uploaded(&query_bytes).and_then(|queries| {
            uploaded(&key_cell_bytes).and_then(|key_cells| {
                uploaded(&value_cell_bytes).and_then(|value_cells| {
                    uploaded(&Self::u32_bytes(&self.page_table)).and_then(|page_table| {
                        uploaded(&Self::u32_bytes(&self.token_page_table_offsets)).and_then(
                            |token_page_table_offsets| {
                                uploaded(&Self::u32_bytes(&self.token_positions)).and_then(
                                    |token_positions| {
                                        uploaded(&Self::u32_bytes(
                                            &self
                                                .query_tiles
                                                .iter()
                                                .flat_map(|tile| tile.to_device_words())
                                                .collect::<Vec<u32>>(),
                                        ))
                                        .and_then(
                                            |query_tiles| {
                                                case_device_memory
                                                    .allocated(query_bytes.len())
                                                    .and_then(|output| {
                                                        self.attend(
                                                            kernels,
                                                            element,
                                                            &key_split_buffers,
                                                            [
                                                                &queries,
                                                                &key_cells,
                                                                &value_cells,
                                                                &page_table,
                                                                &token_page_table_offsets,
                                                                &token_positions,
                                                                &query_tiles,
                                                                &output,
                                                            ],
                                                        )
                                                        .and_then(|()| {
                                                            case_device_memory
                                                                .downloaded(&output, &Bf16Dtype)
                                                        })
                                                    })
                                            },
                                        )
                                    },
                                )
                            },
                        )
                    })
                })
            })
        })
    }

    fn kv_cell(
        &self,
        &AttendHeadsCaseDimensions {
            tokens_per_page, ..
        }: &AttendHeadsCaseDimensions,
        page_table_offset: u32,
        key_position: u32,
    ) -> Result<usize, KernelFamiliesTestsError> {
        usize::try_from(page_table_offset)
            .and_then(|page_table_offset| {
                usize::try_from(key_position).map(|key_position| [page_table_offset, key_position])
            })
            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
            .and_then(|[page_table_offset, key_position]| {
                key_position
                    .checked_div(tokens_per_page)
                    .and_then(|page_index| page_table_offset.checked_add(page_index))
                    .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
                    .and_then(|entry| {
                        self.page_table
                            .get(entry)
                            .ok_or(KernelFamiliesTestsError::PageTableEntryMissing { entry })
                    })
                    .and_then(|&page| {
                        usize::try_from(page)
                            .map_err(KernelFamiliesTestsError::DimensionExceedsUsize)
                    })
                    .and_then(|page| {
                        page.checked_mul(tokens_per_page)
                            .and_then(|page_start| {
                                key_position
                                    .checked_rem(tokens_per_page)
                                    .and_then(|page_offset| page_start.checked_add(page_offset))
                            })
                            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
                    })
            })
    }

    fn map_query_heads(
        &self,
        head_output: impl Fn(&ScaledDotProductAttention, &[f64], &[Vec<f64>], &[Vec<f64>]) -> Vec<f64>,
    ) -> Result<Vec<f64>, KernelFamiliesTestsError> {
        AttendHeadsCaseDimensions::new(
            self.head_dimension,
            self.query_head_count,
            self.key_value_head_count,
            self.tokens_per_page,
        )
        .and_then(|dimensions| {
            Bf16Rounding::rounded_values(&self.queries).and_then(|queries| {
                Bf16Rounding::rounded_values(&self.key_cells).and_then(|key_cells| {
                    Bf16Rounding::rounded_values(&self.value_cells).and_then(|value_cells| {
                        let attention = ScaledDotProductAttention {
                            scale: self.scale,
                            head_dimension: dimensions.head_dimension,
                        };

                        queries
                            .chunks_exact(dimensions.token_query_element_count)
                            .zip(
                                self.token_page_table_offsets
                                    .iter()
                                    .zip(&self.token_positions),
                            )
                            .map(|(token_queries, (&page_table_offset, &position))| {
                                token_queries
                                    .chunks_exact(dimensions.head_dimension)
                                    .enumerate()
                                    .map(|(query_head, query)| {
                                        query_head
                                            .checked_div(dimensions.query_heads_per_key_value_head)
                                            .ok_or(KernelFamiliesTestsError::CaseArithmeticOverflow)
                                            .and_then(|key_value_head| {
                                                (0..=position)
                                                    .map(|key_position| {
                                                        self.kv_cell(
                                                            &dimensions,
                                                            page_table_offset,
                                                            key_position,
                                                        )
                                                        .and_then(|slot| {
                                                            dimensions
                                                                .slot_head(
                                                                    &key_cells,
                                                                    slot,
                                                                    key_value_head,
                                                                )
                                                                .and_then(|key| {
                                                                    dimensions
                                                                        .slot_head(
                                                                            &value_cells,
                                                                            slot,
                                                                            key_value_head,
                                                                        )
                                                                        .map(|value| [key, value])
                                                                })
                                                        })
                                                    })
                                                    .collect::<Result<
                                                        Vec<[Vec<f64>; 2]>,
                                                        KernelFamiliesTestsError,
                                                    >>(
                                                    )
                                                    .map(|key_value_pairs| {
                                                        let [keys, values]: [Vec<Vec<f64>>; 2] = [
                                                            key_value_pairs
                                                                .iter()
                                                                .map(|[key, _]| key.clone())
                                                                .collect(),
                                                            key_value_pairs
                                                                .iter()
                                                                .map(|[_, value]| value.clone())
                                                                .collect(),
                                                        ];

                                                        head_output(
                                                            &attention, query, &keys, &values,
                                                        )
                                                    })
                                            })
                                    })
                                    .collect::<Result<Vec<Vec<f64>>, KernelFamiliesTestsError>>()
                            })
                            .collect::<Result<Vec<Vec<Vec<f64>>>, KernelFamiliesTestsError>>()
                            .map(|tokens| tokens.into_iter().flatten().flatten().collect())
                    })
                })
            })
        })
    }

    fn u32_bytes(values: &[u32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    }
}
