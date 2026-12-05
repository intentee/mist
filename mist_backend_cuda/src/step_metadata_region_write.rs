pub struct StepMetadataRegionWrite<'values> {
    pub region_byte_offset: usize,
    pub region_byte_count: usize,
    pub values: &'values [u32],
}
