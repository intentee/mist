use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeltaRuleTokenGateInputs {
    pub decay_inputs: TokenRowColumns,
    pub beta_inputs: TokenRowColumns,
}
