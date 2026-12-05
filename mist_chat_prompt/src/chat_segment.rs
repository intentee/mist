use crate::chat_marker::ChatMarker;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatSegment {
    FixedText(&'static str),
    Marker(ChatMarker),
    Text(String),
}
