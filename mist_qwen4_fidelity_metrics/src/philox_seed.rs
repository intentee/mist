/// 64-bit deterministic seed split into two 32-bit key words for Philox4x32-10.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhiloxSeed(pub u64);

impl PhiloxSeed {
    #[must_use]
    pub const fn key_words(self) -> [u32; 2] {
        let bytes = self.0.to_le_bytes();

        [
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
        ]
    }
}
