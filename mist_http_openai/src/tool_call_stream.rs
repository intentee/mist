use mist_token_constraint::grammar_capture::GrammarCapture;

use crate::declared_tools::DeclaredTools;

pub enum ToolCallStream {
    Disabled,
    Enabled {
        declared_tools: DeclaredTools,
        pending_grammar_captures: Vec<GrammarCapture>,
        emitted_tool_call_count: usize,
    },
}

impl ToolCallStream {
    pub fn accept_grammar_captures(&mut self, completed_grammar_captures: Vec<GrammarCapture>) {
        if let Self::Enabled {
            pending_grammar_captures,
            ..
        } = self
        {
            pending_grammar_captures.extend(completed_grammar_captures);
        }
    }
}
