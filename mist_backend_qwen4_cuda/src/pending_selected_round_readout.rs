use crate::selected_readout_destination::SelectedReadoutDestination;

/// Pending asynchronous D2H selective option-logit readout awaiting `compute_stream` synchronization.
pub struct PendingSelectedRoundReadout {
    pub destinations: Vec<SelectedReadoutDestination>,
    pub aligned_column_count: usize,
    pub byte_count: usize,
}
