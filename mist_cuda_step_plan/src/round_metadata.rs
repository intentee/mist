use mist_attention_query_tile::attention_query_tile::AttentionQueryTile;
use mist_cuda_memory_layout::cuda_step_metadata_region_byte_offsets::CudaStepMetadataRegionByteOffsets;
use mist_cuda_memory_layout::cuda_step_metadata_regions::CudaStepMetadataRegions;
use mist_segment_chunk::segment_chunk::SegmentChunk;

use crate::cuda_step_plan_error::CudaStepPlanError;
use crate::step_metadata_region::StepMetadataRegion;
use crate::step_metadata_region_write::StepMetadataRegionWrite;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoundMetadata {
    pub token_ids: Vec<u32>,
    pub token_positions: Vec<u32>,
    pub token_page_table_offsets: Vec<u32>,
    pub readout_row_indices: Vec<u32>,
    pub sequence_token_starts: Vec<u32>,
    pub sequence_token_counts: Vec<u32>,
    pub sequence_slots: Vec<u32>,
    pub attention_query_tiles: Vec<AttentionQueryTile>,
    pub delta_rule_chunks: Vec<SegmentChunk>,
    pub convolution_token_chunks: Vec<SegmentChunk>,
    pub sequence_mid_segment_snapshot_starts: Vec<u32>,
    pub sequence_mid_segment_snapshot_counts: Vec<u32>,
    pub mid_segment_snapshot_token_counts_in_segment: Vec<u32>,
    pub token_key_split_offsets: Vec<u32>,
}

impl RoundMetadata {
    /// # Errors
    ///
    /// Returns the [`CudaStepPlanError`] naming a region whose values exceed it or the metadata span.
    pub fn written_step_metadata<'bytes>(
        &self,
        regions: &CudaStepMetadataRegions,
        mid_segment_snapshot_fragment_address_words: &[u32],
        step_metadata_bytes: &'bytes mut [u8],
    ) -> Result<&'bytes [u8], CudaStepPlanError> {
        let CudaStepMetadataRegionByteOffsets {
            attention_query_tiles,
            delta_rule_chunks,
            convolution_token_chunks,
            mid_segment_snapshot_fragment_addresses,
            ..
        } = regions.region_byte_offsets;
        let attention_query_tile_words: Vec<u32> = self
            .attention_query_tiles
            .iter()
            .copied()
            .flat_map(AttentionQueryTile::to_device_words)
            .collect();
        let delta_rule_chunk_words: Vec<u32> = self
            .delta_rule_chunks
            .iter()
            .copied()
            .flat_map(SegmentChunk::to_device_words)
            .collect();
        let convolution_token_chunk_words: Vec<u32> = self
            .convolution_token_chunks
            .iter()
            .copied()
            .flat_map(SegmentChunk::to_device_words)
            .collect();

        self.region_writes_of_listed_values(regions)
            .into_iter()
            .chain([
                StepMetadataRegionWrite {
                    region: StepMetadataRegion::AttentionQueryTiles,
                    device_region: &regions.attention_query_tiles,
                    byte_offset_in_span: attention_query_tiles,
                    values: &attention_query_tile_words,
                },
                StepMetadataRegionWrite {
                    region: StepMetadataRegion::DeltaRuleChunks,
                    device_region: &regions.delta_rule_chunks,
                    byte_offset_in_span: delta_rule_chunks,
                    values: &delta_rule_chunk_words,
                },
                StepMetadataRegionWrite {
                    region: StepMetadataRegion::ConvolutionTokenChunks,
                    device_region: &regions.convolution_token_chunks,
                    byte_offset_in_span: convolution_token_chunks,
                    values: &convolution_token_chunk_words,
                },
                StepMetadataRegionWrite {
                    region: StepMetadataRegion::MidSegmentSnapshotFragmentAddresses,
                    device_region: &regions.mid_segment_snapshot_fragment_addresses,
                    byte_offset_in_span: mid_segment_snapshot_fragment_addresses,
                    values: mid_segment_snapshot_fragment_address_words,
                },
            ])
            .try_fold(0_usize, |furthest_written_end_in_span, region_write| {
                region_write
                    .written_into(step_metadata_bytes)
                    .map(|written_end_in_span| {
                        furthest_written_end_in_span.max(written_end_in_span)
                    })
            })
            .and_then(|furthest_written_end_in_span| {
                let span_byte_count = step_metadata_bytes.len();

                step_metadata_bytes
                    .get(..furthest_written_end_in_span)
                    .ok_or(CudaStepPlanError::StepMetadataPastItsSpan {
                        written_byte_count: furthest_written_end_in_span,
                        span_byte_count,
                    })
            })
    }

    fn region_writes_of_listed_values<'values>(
        &'values self,
        CudaStepMetadataRegions {
            token_ids,
            token_positions,
            token_page_table_offsets,
            readout_row_indices,
            sequence_token_starts,
            sequence_token_counts,
            sequence_slots,
            token_key_split_offsets,
            sequence_mid_segment_snapshot_starts,
            sequence_mid_segment_snapshot_counts,
            mid_segment_snapshot_token_counts_in_segment,
            region_byte_offsets: offsets,
            ..
        }: &'values CudaStepMetadataRegions,
    ) -> [StepMetadataRegionWrite<'values>; 11] {
        let write = |region, device_region, byte_offset_in_span, values| StepMetadataRegionWrite {
            region,
            device_region,
            byte_offset_in_span,
            values,
        };

        [
            write(
                StepMetadataRegion::TokenIds,
                token_ids,
                offsets.token_ids,
                &self.token_ids,
            ),
            write(
                StepMetadataRegion::TokenPositions,
                token_positions,
                offsets.token_positions,
                &self.token_positions,
            ),
            write(
                StepMetadataRegion::TokenPageTableOffsets,
                token_page_table_offsets,
                offsets.token_page_table_offsets,
                &self.token_page_table_offsets,
            ),
            write(
                StepMetadataRegion::ReadoutRowIndices,
                readout_row_indices,
                offsets.readout_row_indices,
                &self.readout_row_indices,
            ),
            write(
                StepMetadataRegion::SequenceTokenStarts,
                sequence_token_starts,
                offsets.sequence_token_starts,
                &self.sequence_token_starts,
            ),
            write(
                StepMetadataRegion::SequenceTokenCounts,
                sequence_token_counts,
                offsets.sequence_token_counts,
                &self.sequence_token_counts,
            ),
            write(
                StepMetadataRegion::SequenceSlots,
                sequence_slots,
                offsets.sequence_slots,
                &self.sequence_slots,
            ),
            write(
                StepMetadataRegion::TokenKeySplitOffsets,
                token_key_split_offsets,
                offsets.token_key_split_offsets,
                &self.token_key_split_offsets,
            ),
            write(
                StepMetadataRegion::SequenceMidSegmentSnapshotStarts,
                sequence_mid_segment_snapshot_starts,
                offsets.sequence_mid_segment_snapshot_starts,
                &self.sequence_mid_segment_snapshot_starts,
            ),
            write(
                StepMetadataRegion::SequenceMidSegmentSnapshotCounts,
                sequence_mid_segment_snapshot_counts,
                offsets.sequence_mid_segment_snapshot_counts,
                &self.sequence_mid_segment_snapshot_counts,
            ),
            write(
                StepMetadataRegion::MidSegmentSnapshotTokenCountsInSegment,
                mid_segment_snapshot_token_counts_in_segment,
                offsets.mid_segment_snapshot_token_counts_in_segment,
                &self.mid_segment_snapshot_token_counts_in_segment,
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
    use mist_cuda_memory_layout::cuda_step_metadata_region_byte_offsets::CudaStepMetadataRegionByteOffsets;
    use mist_cuda_memory_layout::cuda_step_metadata_regions::CudaStepMetadataRegions;
    use mist_segment_chunk::segment_chunk::SegmentChunk;

    use super::RoundMetadata;
    use crate::cuda_step_plan_error::CudaStepPlanError;
    use crate::step_metadata_region::StepMetadataRegion;

    const REGION: CudaDeviceRegion = CudaDeviceRegion {
        device_pointer: 0,
        byte_count: 64,
    };

    fn regions_of_64_bytes_in_field_order() -> CudaStepMetadataRegions {
        CudaStepMetadataRegions {
            span: CudaDeviceRegion {
                device_pointer: 0,
                byte_count: 960,
            },
            token_ids: REGION,
            token_positions: REGION,
            token_page_table_offsets: REGION,
            readout_row_indices: REGION,
            sequence_token_starts: REGION,
            sequence_token_counts: REGION,
            sequence_slots: REGION,
            attention_query_tiles: REGION,
            delta_rule_chunks: REGION,
            convolution_token_chunks: REGION,
            sequence_mid_segment_snapshot_starts: REGION,
            sequence_mid_segment_snapshot_counts: REGION,
            mid_segment_snapshot_token_counts_in_segment: REGION,
            mid_segment_snapshot_fragment_addresses: REGION,
            token_key_split_offsets: REGION,
            region_byte_offsets: CudaStepMetadataRegionByteOffsets {
                token_ids: 0,
                token_positions: 64,
                token_page_table_offsets: 128,
                readout_row_indices: 192,
                sequence_token_starts: 256,
                sequence_token_counts: 320,
                sequence_slots: 384,
                attention_query_tiles: 448,
                delta_rule_chunks: 512,
                convolution_token_chunks: 576,
                sequence_mid_segment_snapshot_starts: 640,
                sequence_mid_segment_snapshot_counts: 704,
                mid_segment_snapshot_token_counts_in_segment: 768,
                mid_segment_snapshot_fragment_addresses: 832,
                token_key_split_offsets: 896,
            },
        }
    }

    fn metadata_with_token_ids(token_ids: Vec<u32>) -> RoundMetadata {
        RoundMetadata {
            token_ids,
            token_positions: Vec::new(),
            token_page_table_offsets: Vec::new(),
            readout_row_indices: Vec::new(),
            sequence_token_starts: Vec::new(),
            sequence_token_counts: Vec::new(),
            sequence_slots: Vec::new(),
            attention_query_tiles: Vec::new(),
            delta_rule_chunks: Vec::new(),
            convolution_token_chunks: Vec::new(),
            sequence_mid_segment_snapshot_starts: Vec::new(),
            sequence_mid_segment_snapshot_counts: Vec::new(),
            mid_segment_snapshot_token_counts_in_segment: Vec::new(),
            token_key_split_offsets: Vec::new(),
        }
    }

    #[test]
    fn values_land_at_their_region_offsets_in_little_endian() {
        let mut step_metadata_bytes = vec![0_u8; 960];
        let metadata = RoundMetadata {
            delta_rule_chunks: vec![SegmentChunk {
                sequence: 3,
                chunk_of_segment: 4,
            }],
            ..metadata_with_token_ids(vec![1, 2])
        };
        let written = metadata
            .written_step_metadata(
                &regions_of_64_bytes_in_field_order(),
                &[9],
                &mut step_metadata_bytes,
            )
            .unwrap();

        assert_eq!(
            [
                written.get(..8),
                written.get(512..520),
                written.get(832..840)
            ],
            [
                Some([1, 0, 0, 0, 2, 0, 0, 0].as_slice()),
                Some([3, 0, 0, 0, 4, 0, 0, 0].as_slice()),
                Some([9, 0, 0, 0, 0, 0, 0, 0].as_slice()),
            ]
        );
    }

    #[test]
    fn written_prefix_reaches_the_offset_of_the_furthest_region() {
        assert_eq!(
            metadata_with_token_ids(vec![1])
                .written_step_metadata(
                    &regions_of_64_bytes_in_field_order(),
                    &[],
                    &mut vec![0_u8; 960]
                )
                .map(<[u8]>::len)
                .ok(),
            Some(896)
        );
    }

    #[test]
    fn values_past_their_region_are_rejected_naming_the_region() {
        assert!(matches!(
            metadata_with_token_ids(vec![0; 17]).written_step_metadata(
                &regions_of_64_bytes_in_field_order(),
                &[],
                &mut vec![0_u8; 960],
            ),
            Err(CudaStepPlanError::StepMetadataPastItsRegion {
                region: StepMetadataRegion::TokenIds,
                value_byte_count: 68,
                region_byte_count: 64,
            })
        ));
    }

    #[test]
    fn region_past_the_span_is_rejected_naming_the_region() {
        assert!(matches!(
            RoundMetadata {
                sequence_slots: vec![7],
                ..metadata_with_token_ids(Vec::new())
            }
            .written_step_metadata(
                &regions_of_64_bytes_in_field_order(),
                &[],
                &mut vec![0_u8; 386],
            ),
            Err(CudaStepPlanError::StepMetadataRegionPastItsSpan {
                region: StepMetadataRegion::SequenceSlots,
                byte_offset_in_span: 384,
                value_byte_count: 4,
                span_byte_count: 386,
            })
        ));
    }
}
