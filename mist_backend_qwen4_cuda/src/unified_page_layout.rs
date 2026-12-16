use std::num::NonZeroU32;
use std::num::NonZeroU64;

use mist_cuda_gated_delta_rule_kernels::delta_rule_chunk_coefficients::DeltaRuleChunkCoefficients;

use crate::arena_builder::ArenaBuilder;
use crate::gdn_layer_fragment_offsets::GdnLayerFragmentOffsets;
use crate::page_byte_slice::PageByteSlice;
use crate::qsa_layer_page_offsets::QsaLayerPageOffsets;
use crate::qwen4_backend_capacity::Qwen4BackendCapacity;
use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;
use crate::qwen4_model_dimensions::Qwen4ModelDimensions;
use crate::unified_fragment_location::UnifiedFragmentLocation;

const PAGE_FRAGMENT_ALIGNMENT_BYTES: usize = 256;

struct PagePacker {
    page_stride_bytes: usize,
    page_index: usize,
    offset: usize,
}

impl PagePacker {
    const fn new(page_stride_bytes: usize) -> Self {
        Self {
            page_stride_bytes,
            page_index: 0,
            offset: 0,
        }
    }

    fn pack_contiguous(
        &mut self,
        byte_count: usize,
    ) -> Result<UnifiedFragmentLocation, Qwen4CudaBackendError> {
        if byte_count > self.page_stride_bytes {
            return Err(Qwen4CudaBackendError::InvalidConfiguration {
                reason: "GDN state fragment exceeds unified page byte capacity",
            });
        }
        self.offset
            .checked_next_multiple_of(PAGE_FRAGMENT_ALIGNMENT_BYTES)
            .and_then(|aligned_offset| {
                aligned_offset
                    .checked_add(byte_count)
                    .map(|end| (aligned_offset, end))
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
            .map(|(aligned_offset, end)| {
                let (page_index, offset_in_page, next_offset) = if end <= self.page_stride_bytes {
                    (self.page_index, aligned_offset, end)
                } else {
                    (self.page_index.saturating_add(1), 0, byte_count)
                };
                self.page_index = page_index;
                self.offset = next_offset;
                UnifiedFragmentLocation {
                    page_index,
                    offset_in_page,
                }
            })
    }

    fn pack_slices(&mut self, mut remaining_bytes: usize) -> Vec<PageByteSlice> {
        let mut slices = Vec::new();
        while remaining_bytes > 0 {
            let aligned_offset = self
                .offset
                .checked_next_multiple_of(PAGE_FRAGMENT_ALIGNMENT_BYTES)
                .unwrap_or(self.page_stride_bytes);
            if aligned_offset >= self.page_stride_bytes {
                self.page_index = self.page_index.saturating_add(1);
                self.offset = 0;
            } else {
                self.offset = aligned_offset;
            }
            let available = self.page_stride_bytes.saturating_sub(self.offset);
            let chunk = remaining_bytes.min(available);
            slices.push(PageByteSlice {
                page_index: self.page_index,
                offset_in_page: self.offset,
                byte_count: chunk,
            });
            self.offset = self.offset.saturating_add(chunk);
            remaining_bytes = remaining_bytes.saturating_sub(chunk);
        }
        slices
    }

    const fn page_count(&self) -> usize {
        self.page_index.saturating_add(1)
    }
}

struct PlannedQsaPage {
    page_stride_bytes: usize,
    bytes_per_kv_page: NonZeroU64,
    page_stride_bf16_elements: NonZeroU32,
    qsa_layer_offsets: Vec<QsaLayerPageOffsets>,
}

struct FragmentSizes {
    conv_state: usize,
    value_head_state: usize,
    open_chunk_rows: usize,
    open_chunk_keys: usize,
    ple_slot: usize,
    qsa_tail_slot: usize,
    last_hyper_state: usize,
}

struct OpenChunkCounts {
    open_chunk_slot_bytes: usize,
    fragments_per_slot: NonZeroU32,
    kv_pages_per_recurrent_state: NonZeroU32,
}

struct PackedRecurrentLayout {
    persistent_page_count: usize,
    kv_pages_per_recurrent_state: NonZeroU32,
    fragments_per_slot: NonZeroU32,
    fragment_locations: Vec<UnifiedFragmentLocation>,
    open_chunk_slot_bytes: usize,
    open_chunk_fragment_offsets: Vec<usize>,
    layer_fragments: Vec<GdnLayerFragmentOffsets>,
    ple_snapshot_slices: Vec<PageByteSlice>,
    qsa_tail_snapshot_slices: Vec<Vec<PageByteSlice>>,
    last_hyper_state_snapshot_slices: Vec<PageByteSlice>,
}

/// Deterministic page-major layout shared by QSA KV pages and persistent recurrent state slots in one unified GPU pool.
#[derive(Clone, Debug)]
pub struct UnifiedPageLayout {
    pub page_stride_bytes: usize,
    pub bytes_per_kv_page: NonZeroU64,
    pub page_stride_bf16_elements: NonZeroU32,
    pub qsa_layer_offsets: Vec<QsaLayerPageOffsets>,
    pub persistent_page_count: usize,
    pub kv_pages_per_recurrent_state: NonZeroU32,
    pub fragments_per_slot: NonZeroU32,
    pub fragment_locations: Vec<UnifiedFragmentLocation>,
    pub open_chunk_slot_bytes: usize,
    pub open_chunk_fragment_offsets: Vec<usize>,
    pub layer_fragments: Vec<GdnLayerFragmentOffsets>,
    pub ple_slot_bytes: usize,
    pub qsa_tail_slot_bytes: usize,
    pub hyper_state_row_bytes: usize,
    pub ple_snapshot_slices: Vec<PageByteSlice>,
    pub qsa_tail_snapshot_slices: Vec<Vec<PageByteSlice>>,
    pub last_hyper_state_snapshot_slices: Vec<PageByteSlice>,
}

impl UnifiedPageLayout {
    pub fn plan(
        dimensions: &Qwen4ModelDimensions,
        capacity: &Qwen4BackendCapacity,
    ) -> Result<Self, Qwen4CudaBackendError> {
        Self::plan_qsa_page(dimensions, capacity).and_then(
            |PlannedQsaPage {
                 page_stride_bytes,
                 bytes_per_kv_page,
                 page_stride_bf16_elements,
                 qsa_layer_offsets,
             }| {
                Self::fragment_sizes(dimensions).and_then(|sizes| {
                    Self::pack_recurrent_fragments(dimensions, page_stride_bytes, &sizes).map(
                        |PackedRecurrentLayout {
                             persistent_page_count,
                             kv_pages_per_recurrent_state,
                             fragments_per_slot,
                             fragment_locations,
                             open_chunk_slot_bytes,
                             open_chunk_fragment_offsets,
                             layer_fragments,
                             ple_snapshot_slices,
                             qsa_tail_snapshot_slices,
                             last_hyper_state_snapshot_slices,
                         }| Self {
                            page_stride_bytes,
                            bytes_per_kv_page,
                            page_stride_bf16_elements,
                            qsa_layer_offsets,
                            persistent_page_count,
                            kv_pages_per_recurrent_state,
                            fragments_per_slot,
                            fragment_locations,
                            open_chunk_slot_bytes,
                            open_chunk_fragment_offsets,
                            layer_fragments,
                            ple_slot_bytes: sizes.ple_slot,
                            qsa_tail_slot_bytes: sizes.qsa_tail_slot,
                            hyper_state_row_bytes: sizes.last_hyper_state,
                            ple_snapshot_slices,
                            qsa_tail_snapshot_slices,
                            last_hyper_state_snapshot_slices,
                        },
                    )
                })
            },
        )
    }

    fn checked_open_chunk_counts(
        raw_open_bytes: usize,
        persistent_fragment_count: usize,
        open_chunk_fragment_count: usize,
        persistent_page_count: usize,
    ) -> Result<OpenChunkCounts, Qwen4CudaBackendError> {
        raw_open_bytes
            .checked_next_multiple_of(PAGE_FRAGMENT_ALIGNMENT_BYTES)
            .zip(persistent_fragment_count.checked_add(open_chunk_fragment_count))
            .and_then(|(open_chunk_slot_bytes, total_fragments)| {
                u32::try_from(total_fragments)
                    .ok()
                    .and_then(NonZeroU32::new)
                    .zip(
                        u32::try_from(persistent_page_count)
                            .ok()
                            .and_then(NonZeroU32::new),
                    )
                    .map(
                        |(fragments_per_slot, kv_pages_per_recurrent_state)| OpenChunkCounts {
                            open_chunk_slot_bytes,
                            fragments_per_slot,
                            kv_pages_per_recurrent_state,
                        },
                    )
            })
            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
    }

    fn fragment_sizes(
        dimensions: &Qwen4ModelDimensions,
    ) -> Result<FragmentSizes, Qwen4CudaBackendError> {
        let tokens_per_chunk = DeltaRuleChunkCoefficients::tokens_per_chunk().get();
        let key_dim = dimensions.linear_attention_key_head_dim.get();
        let value_dim = dimensions.linear_attention_value_head_dim.get();
        let state_scalar_bytes = size_of::<f32>();
        let tail_len = dimensions.indexer_compress_ratio.get().saturating_sub(1);

        ArenaBuilder::checked_product_bytes(
            &[
                dimensions
                    .linear_attention_conv_kernel_size
                    .get()
                    .saturating_sub(1),
                dimensions.gdn_qkv_width(),
            ],
            size_of::<f32>(),
        )
        .and_then(|conv_state| {
            ArenaBuilder::checked_product_bytes(&[key_dim, value_dim], state_scalar_bytes).and_then(
                |value_head_state| {
                    tokens_per_chunk
                        .checked_mul(value_dim)
                        .and_then(|elements| elements.checked_add(tokens_per_chunk))
                        .and_then(|elements| {
                            tokens_per_chunk
                                .checked_mul(tokens_per_chunk)
                                .and_then(|tri| elements.checked_add(tri))
                        })
                        .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                        .and_then(|open_chunk_elements| {
                            ArenaBuilder::checked_product_bytes(
                                &[open_chunk_elements],
                                size_of::<f32>(),
                            )
                        })
                        .and_then(|open_chunk_rows| {
                            ArenaBuilder::checked_product_bytes(
                                &[tokens_per_chunk, key_dim],
                                size_of::<u16>(),
                            )
                            .and_then(|open_chunk_keys| {
                                ArenaBuilder::checked_product_bytes(
                                    &[dimensions.ple_conv_state_length(), dimensions.hyper_width()],
                                    size_of::<u16>(),
                                )
                                .and_then(|ple_slot| {
                                    ArenaBuilder::checked_product_bytes(
                                        &[tail_len, dimensions.indexer_head_dim.get()],
                                        size_of::<u16>(),
                                    )
                                    .and_then(
                                        |qsa_tail_slot| {
                                            ArenaBuilder::checked_product_bytes(
                                                &[dimensions.hyper_width()],
                                                size_of::<u16>(),
                                            )
                                            .map(
                                                |last_hyper_state| FragmentSizes {
                                                    conv_state,
                                                    value_head_state,
                                                    open_chunk_rows,
                                                    open_chunk_keys,
                                                    ple_slot,
                                                    qsa_tail_slot,
                                                    last_hyper_state,
                                                },
                                            )
                                        },
                                    )
                                })
                            })
                        })
                },
            )
        })
    }

    fn pack_recurrent_fragments(
        dimensions: &Qwen4ModelDimensions,
        page_stride_bytes: usize,
        &FragmentSizes {
            conv_state,
            value_head_state,
            open_chunk_rows,
            open_chunk_keys,
            ple_slot,
            qsa_tail_slot,
            last_hyper_state,
        }: &FragmentSizes,
    ) -> Result<PackedRecurrentLayout, Qwen4CudaBackendError> {
        let gdn_layers = dimensions.gdn_layer_count();
        let main_qsa_layers = dimensions.qsa_layer_count();
        let value_heads = dimensions.linear_attention_value_head_count.get();
        let key_heads = dimensions.linear_attention_key_head_count.get();

        let mut packer = PagePacker::new(page_stride_bytes);
        let mut fragment_locations = Vec::new();
        let mut persistent_layer_starts = Vec::with_capacity(gdn_layers as usize);

        (0..gdn_layers)
            .try_for_each(|_| {
                let conv_fragment = u32::try_from(fragment_locations.len()).unwrap_or(0);
                packer.pack_contiguous(conv_state).and_then(|loc| {
                    fragment_locations.push(loc);
                    let first_value_head_fragment =
                        u32::try_from(fragment_locations.len()).unwrap_or(0);
                    (0..value_heads)
                        .try_for_each(|_| {
                            packer.pack_contiguous(value_head_state).map(|head| {
                                fragment_locations.push(head);
                            })
                        })
                        .map(|()| {
                            persistent_layer_starts
                                .push((conv_fragment, first_value_head_fragment));
                        })
                })
            })
            .and_then(|()| {
                let ple_snapshot_slices = packer.pack_slices(ple_slot);
                let qsa_tail_snapshot_slices: Vec<Vec<PageByteSlice>> = (0..main_qsa_layers)
                    .map(|_| packer.pack_slices(qsa_tail_slot))
                    .collect();
                let last_hyper_state_snapshot_slices = packer.pack_slices(last_hyper_state);
                let persistent_page_count = packer.page_count();

                let mut open_chunk_builder = ArenaBuilder::default();
                let mut open_chunk_fragment_offsets = Vec::new();
                let mut layer_fragments = Vec::with_capacity(gdn_layers as usize);
                let persistent_fragment_count = fragment_locations.len();
                for (conv_fragment, first_value_head_fragment) in persistent_layer_starts {
                    let first_open_chunk_rows_fragment = u32::try_from(
                        persistent_fragment_count.saturating_add(open_chunk_fragment_offsets.len()),
                    )
                    .unwrap_or(0);
                    for _ in 0..value_heads {
                        open_chunk_fragment_offsets
                            .push(open_chunk_builder.reserve(open_chunk_rows).byte_offset);
                    }
                    let first_open_chunk_keys_fragment = u32::try_from(
                        persistent_fragment_count.saturating_add(open_chunk_fragment_offsets.len()),
                    )
                    .unwrap_or(0);
                    for _ in 0..key_heads {
                        open_chunk_fragment_offsets
                            .push(open_chunk_builder.reserve(open_chunk_keys).byte_offset);
                    }
                    layer_fragments.push(GdnLayerFragmentOffsets {
                        conv: conv_fragment,
                        first_value_head: first_value_head_fragment,
                        first_open_chunk_rows: first_open_chunk_rows_fragment,
                        first_open_chunk_keys: first_open_chunk_keys_fragment,
                    });
                }

                open_chunk_builder.total_bytes().and_then(|raw_open_bytes| {
                    Self::checked_open_chunk_counts(
                        raw_open_bytes,
                        persistent_fragment_count,
                        open_chunk_fragment_offsets.len(),
                        persistent_page_count,
                    )
                    .map(
                        |OpenChunkCounts {
                             open_chunk_slot_bytes,
                             fragments_per_slot,
                             kv_pages_per_recurrent_state,
                         }| {
                            PackedRecurrentLayout {
                                persistent_page_count,
                                kv_pages_per_recurrent_state,
                                fragments_per_slot,
                                fragment_locations,
                                open_chunk_slot_bytes,
                                open_chunk_fragment_offsets,
                                layer_fragments,
                                ple_snapshot_slices,
                                qsa_tail_snapshot_slices,
                                last_hyper_state_snapshot_slices,
                            }
                        },
                    )
                })
            })
    }

    fn plan_qsa_page(
        dimensions: &Qwen4ModelDimensions,
        capacity: &Qwen4BackendCapacity,
    ) -> Result<PlannedQsaPage, Qwen4CudaBackendError> {
        let qsa_layers = dimensions.qsa_layer_count();
        let kv_heads = dimensions.full_attention_kv_head_count.get();
        let tokens_per_page = capacity.tokens_per_kv_page.get();
        let head_dim = dimensions.full_attention_head_dim.get();
        let key_blocks_per_page = capacity.key_blocks_per_kv_page(dimensions);
        let idx_dim = dimensions.indexer_head_dim.get();

        ArenaBuilder::checked_product_bytes(
            &[kv_heads, tokens_per_page, head_dim],
            size_of::<u16>(),
        )
        .and_then(|single_kv_bytes| {
            ArenaBuilder::checked_product_bytes(&[key_blocks_per_page, idx_dim], size_of::<u16>())
                .and_then(|compressed_keys_bytes| {
                    let mut page_builder = ArenaBuilder::default();
                    let mut qsa_layer_offsets = Vec::with_capacity(qsa_layers as usize);
                    for _ in 0..qsa_layers {
                        let keys = page_builder.reserve(single_kv_bytes).byte_offset;
                        let values = page_builder.reserve(single_kv_bytes).byte_offset;
                        let compressed_keys =
                            page_builder.reserve(compressed_keys_bytes).byte_offset;
                        qsa_layer_offsets.push(QsaLayerPageOffsets {
                            keys,
                            values,
                            compressed_keys,
                        });
                    }

                    page_builder.total_bytes().and_then(|raw_bytes| {
                        raw_bytes
                            .checked_next_multiple_of(PAGE_FRAGMENT_ALIGNMENT_BYTES)
                            .and_then(|page_stride_bytes| {
                                u64::try_from(page_stride_bytes)
                                    .ok()
                                    .and_then(NonZeroU64::new)
                                    .zip(
                                        page_stride_bytes
                                            .checked_div(size_of::<u16>())
                                            .and_then(|elements| u32::try_from(elements).ok())
                                            .and_then(NonZeroU32::new),
                                    )
                                    .map(|(bytes_per_kv_page, page_stride_bf16_elements)| {
                                        PlannedQsaPage {
                                            page_stride_bytes,
                                            bytes_per_kv_page,
                                            page_stride_bf16_elements,
                                            qsa_layer_offsets,
                                        }
                                    })
                            })
                            .ok_or(Qwen4CudaBackendError::ByteSizeOverflow)
                    })
                })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::PagePacker;
    use crate::qwen4_cuda_backend_error::Qwen4CudaBackendError;

    #[test]
    fn page_packer_rejects_fragment_exceeding_page_stride() {
        let mut packer = PagePacker::new(256);
        assert!(matches!(
            packer.pack_contiguous(512),
            Err(Qwen4CudaBackendError::InvalidConfiguration { .. })
        ));
    }
}
