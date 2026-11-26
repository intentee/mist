use mist_tokenizer::text_piece::TextPiece;

pub struct ClefOptionPiece<'codec> {
    pub payload: TextPiece<'codec>,
    pub request_index: usize,
}
