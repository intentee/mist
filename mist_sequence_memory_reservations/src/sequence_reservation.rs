#[derive(Debug, Eq, PartialEq)]
pub struct SequenceReservation {
    pub sequence_slot: u32,
    pub kv_pages: Vec<u32>,
    pub recurrent_state_pages: Vec<u32>,
    pub private_snapshot_kv_pages: Vec<u32>,
}
