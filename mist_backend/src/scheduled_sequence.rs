use crate::kv_page_table_source::KvPageTableSource;
use crate::recurrent_state_snapshot_save::RecurrentStateSnapshotSave;
use crate::recurrent_state_source::RecurrentStateSource;
use crate::sequence_readout::SequenceReadout;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ScheduledSequence {
    pub state_slot: u32,
    pub kv_page_table_source: KvPageTableSource,
    pub first_new_token_position: u32,
    pub new_token_ids: Vec<u32>,
    pub readout: SequenceReadout,
    pub recurrent_state_source: RecurrentStateSource,
    pub recurrent_state_snapshot_saves: Vec<RecurrentStateSnapshotSave>,
}
