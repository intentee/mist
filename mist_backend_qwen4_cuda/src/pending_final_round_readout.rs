use crate::pending_readout_kind::PendingReadoutKind;
use crate::readout_destination::ReadoutDestination;

/// Metadata for decoding the final round's asynchronous D2H readout after `compute_stream` synchronizes.
pub struct PendingFinalRoundReadout {
    pub readout_kind: PendingReadoutKind,
    pub readout_destinations: Vec<ReadoutDestination>,
    pub byte_count: usize,
}
