/// Non-empty readout representation awaiting asynchronous D2H completion on `compute_stream`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PendingReadoutKind {
    HighestLogit,
    GpuSampled,
    FullLogits,
}
