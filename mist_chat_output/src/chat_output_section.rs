#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ChatOutputSection {
    Content,
    Reasoning,
    ToolCall,
}
