use crate::pending_readout_kind::PendingReadoutKind;
use crate::pending_selected_round_readout::PendingSelectedRoundReadout;
use crate::readout_destination::ReadoutDestination;

/// Metadata for decoding the final round's asynchronous D2H readouts after `compute_stream` synchronizes.
pub struct PendingFinalRoundReadout {
    pub readout_kind: Option<PendingReadoutKind>,
    pub readout_destinations: Vec<ReadoutDestination>,
    pub byte_count: usize,
    pub selected: Option<PendingSelectedRoundReadout>,
}
