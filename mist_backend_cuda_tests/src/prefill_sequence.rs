use mist_backend::recurrent_state_source::RecurrentStateSource;
use mist_backend::scheduled_sequence::ScheduledSequence;
use mist_backend::sequence_pages_source::SequencePagesSource;
use mist_backend::sequence_readout::SequenceReadout;

#[must_use]
pub const fn prefill_sequence(
    sequence_slot: u32,
    kv_page_table: Vec<u32>,
    recurrent_state_pages: Vec<u32>,
    new_token_ids: Vec<u32>,
) -> ScheduledSequence {
    ScheduledSequence {
        sequence_slot,
        pages_source: SequencePagesSource::Assigned {
            kv_pages: kv_page_table,
            recurrent_state_pages,
        },
        first_new_token_position: 0,
        new_token_ids,
        readout: SequenceReadout::EveryNewTokenLogits,
        recurrent_state_source: RecurrentStateSource::Zeroed,
        recurrent_state_snapshot_saves: Vec::new(),
    }
}
