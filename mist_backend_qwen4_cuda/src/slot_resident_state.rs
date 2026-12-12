/// Per-active-slot resident page table and PLE trailing two-token history.
#[derive(Clone, Debug)]
pub struct SlotResidentState {
    pub kv_pages: Vec<u32>,
    pub prev_two_tokens: [u32; 2],
}
