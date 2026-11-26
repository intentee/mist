use mist_generation_gateway::grammar_replay::GrammarReplay;

use crate::declared_tools::DeclaredTools;

pub enum ToolCallStream<TTokenConstraint> {
    Disabled,
    Enabled {
        declared_tools: DeclaredTools,
        grammar_replay: GrammarReplay<TTokenConstraint>,
        parsed_capture_count: usize,
        emitted_tool_call_count: usize,
    },
}
