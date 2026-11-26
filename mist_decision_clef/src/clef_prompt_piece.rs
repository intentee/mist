pub enum ClefPromptPiece {
    Marker(u32),
    Text(String),
    Instructions(String),
    OptionPayload(String),
}
