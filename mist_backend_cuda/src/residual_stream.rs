#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualStream {
    Embedded,
    MlpOutputPending,
}
