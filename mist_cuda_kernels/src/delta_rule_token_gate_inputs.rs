use crate::token_row_columns::TokenRowColumns;

#[derive(Clone, Copy, Debug)]
pub struct DeltaRuleTokenGateInputs {
    pub decay_inputs: TokenRowColumns,
    pub beta_inputs: TokenRowColumns,
}
