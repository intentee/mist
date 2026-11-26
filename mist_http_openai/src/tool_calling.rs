use crate::declared_tools::DeclaredTools;

pub enum ToolCalling {
    Disabled,
    Enabled { declared_tools: DeclaredTools },
}
