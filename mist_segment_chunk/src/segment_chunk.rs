#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SegmentChunk {
    pub sequence: u32,
    pub chunk_of_segment: u32,
}

#[cfg(feature = "cuda")]
impl SegmentChunk {
    #[must_use]
    pub const fn to_device_words(self) -> [u32; 2] {
        [self.sequence, self.chunk_of_segment]
    }
}
