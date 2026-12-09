use serde::Deserialize;
use serde_json::Value;

use mist_generation_over_engine_client::output_format::OutputFormat;
use mist_token_constraint::output_grammar::OutputGrammar;

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum NativeOutputConstraint {
    Unconstrained,
    Lark { source: String },
    JsonSchema { schema: Value },
    RegularExpression { pattern: String },
}

impl From<NativeOutputConstraint> for OutputFormat {
    fn from(native_output_constraint: NativeOutputConstraint) -> Self {
        match native_output_constraint {
            NativeOutputConstraint::Unconstrained => Self::Unconstrained,
            NativeOutputConstraint::Lark { source } => Self::Constrained {
                output_grammar: OutputGrammar::Lark { source },
            },
            NativeOutputConstraint::JsonSchema { schema } => Self::Constrained {
                output_grammar: OutputGrammar::JsonSchema { schema },
            },
            NativeOutputConstraint::RegularExpression { pattern } => Self::Constrained {
                output_grammar: OutputGrammar::RegularExpression { pattern },
            },
        }
    }
}
