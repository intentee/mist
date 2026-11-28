#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidualStreamState {
    Complete,
    MlpOutputPending,
}
