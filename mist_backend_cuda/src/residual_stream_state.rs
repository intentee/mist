#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualStreamState {
    NothingPending,
    MlpOutputPending,
}
