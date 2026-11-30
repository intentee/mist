#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TokenGateInputPlacement {
    SeparateRows,
    BetaThenDecayColumnsOfOneRow,
}
