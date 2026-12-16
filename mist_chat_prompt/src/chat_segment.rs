use crate::chat_marker::ChatMarker;
use crate::chat_text_location::ChatTextLocation;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChatSegment {
    FixedText(&'static str),
    Marker(ChatMarker),
    PrefixBoundary,
    Text {
        text: String,
        location: ChatTextLocation,
    },
}
