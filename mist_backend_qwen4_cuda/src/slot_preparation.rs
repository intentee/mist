/// Recurrent state preparation operation to enqueue before a sub-round (device zero or snapshot restore).
#[derive(Clone, Debug)]
pub enum SlotPreparation {
    Zero {
        slot: u32,
        recurrent_state_pages: Vec<u32>,
    },
    CopyFromSnapshot {
        destination_slot: u32,
        destination_pages: Vec<u32>,
        snapshot_pages: Vec<u32>,
    },
}
