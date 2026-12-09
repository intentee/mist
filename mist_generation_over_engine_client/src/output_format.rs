use mist_token_constraint::output_grammar::OutputGrammar;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OutputFormat {
    Constrained { output_grammar: OutputGrammar },
    JsonObject,
    Unconstrained,
}
