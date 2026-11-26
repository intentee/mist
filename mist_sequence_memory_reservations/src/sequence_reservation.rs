#[derive(Debug, Eq, PartialEq)]
pub struct SequenceReservation {
    pub state_slot: u32,
    pub kv_pages: Vec<u32>,
}
