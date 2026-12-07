use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;

use crate::cuda_step_metadata_region_byte_offsets::CudaStepMetadataRegionByteOffsets;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CudaStepMetadataRegions {
    pub span: CudaDeviceRegion,
    pub token_ids: CudaDeviceRegion,
    pub token_positions: CudaDeviceRegion,
    pub token_page_table_offsets: CudaDeviceRegion,
    pub readout_row_indices: CudaDeviceRegion,
    pub sequence_token_starts: CudaDeviceRegion,
    pub sequence_token_counts: CudaDeviceRegion,
    pub sequence_slots: CudaDeviceRegion,
    pub attention_query_tiles: CudaDeviceRegion,
    pub delta_rule_chunks: CudaDeviceRegion,
    pub convolution_token_chunks: CudaDeviceRegion,
    pub sequence_mid_segment_snapshot_starts: CudaDeviceRegion,
    pub sequence_mid_segment_snapshot_counts: CudaDeviceRegion,
    pub mid_segment_snapshot_token_counts_in_segment: CudaDeviceRegion,
    pub mid_segment_snapshot_fragment_addresses: CudaDeviceRegion,
    pub token_key_split_offsets: CudaDeviceRegion,
    pub region_byte_offsets: CudaStepMetadataRegionByteOffsets,
}
