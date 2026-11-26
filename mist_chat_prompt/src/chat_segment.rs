use crate::chat_marker::ChatMarker;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatSegment {
    Marker(ChatMarker),
    Text(String),
}
