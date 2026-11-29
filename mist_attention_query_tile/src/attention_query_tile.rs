#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct AttentionQueryTile {
    pub first_token: u32,
    pub token_count: u32,
}

#[cfg(feature = "cuda")]
impl AttentionQueryTile {
    #[must_use]
    pub const fn to_device_words(self) -> [u32; 2] {
        [self.first_token, self.token_count]
    }
}
