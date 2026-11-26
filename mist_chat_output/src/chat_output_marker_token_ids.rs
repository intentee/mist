#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChatOutputMarkerTokenIds {
    pub think_end: u32,
    pub tool_call_start: u32,
    pub tool_call_end: u32,
}
