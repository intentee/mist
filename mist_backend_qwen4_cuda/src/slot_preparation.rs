/// Device-side recurrent state preparation operation to enqueue before a sub-round.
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
