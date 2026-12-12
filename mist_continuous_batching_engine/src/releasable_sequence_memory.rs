use mist_prefix_cache::prefix_node_id::PrefixNodeId;
use mist_sequence_memory_reservations::sequence_reservation::SequenceReservation;

pub struct ReleasableSequenceMemory {
    pub private_reservation: SequenceReservation,
    pub referenced_node_path: Vec<PrefixNodeId>,
    pub retained_resume_snapshot_node: Option<PrefixNodeId>,
}
