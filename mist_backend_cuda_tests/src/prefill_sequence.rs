use mist_backend::kv_page_table_source::KvPageTableSource;
use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_readout::SequenceReadout;

#[must_use]
pub const fn prefill_sequence(
    state_slot: u32,
    kv_page_table: Vec<u32>,
    new_token_ids: Vec<u32>,
) -> ScheduledSequence {
    ScheduledSequence {
        state_slot,
        kv_page_table_source: KvPageTableSource::Assigned {
            kv_pages: kv_page_table,
        },
        first_new_token_position: 0,
        new_token_ids,
        readout: SequenceReadout::EveryNewTokenLogits,
        recurrent_state_source: RecurrentStateSource::Zeroed,
        recurrent_state_snapshot_saves: Vec::new(),
    }
}
