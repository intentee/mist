/// Which readout kernel is captured inside a bucketed decode CUDA graph.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum DecodeGraphReadoutKind {
    HighestLogit,
    GpuSampled,
}
