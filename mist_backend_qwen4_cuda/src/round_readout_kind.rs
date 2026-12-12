#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RoundReadoutKind {
    None,
    HighestLogit,
    GpuSampled,
    FullLogits,
}
