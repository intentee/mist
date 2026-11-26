#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SegmentToken {
    pub new_token_offset: u32,
    pub token_id: u32,
    pub position: u32,
    pub key_value_slot: u32,
}
