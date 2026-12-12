/// Recurrent state preparation operation to enqueue before a sub-round (device zero or snapshot restore).
#[derive(Clone, Copy, Debug)]
pub enum SlotPreparation {
    Zero {
        slot: u32,
    },
    CopyFromSnapshot {
        destination_slot: u32,
        snapshot_slot: u32,
    },
}
