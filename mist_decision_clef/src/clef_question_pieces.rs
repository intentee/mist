use crate::clef_prompt_piece::ClefPromptPiece;
use crate::clef_question_kind::ClefQuestionKind;

pub struct ClefQuestionPieces<'codec> {
    pub name: String,
    pub kind: ClefQuestionKind,
    pub pieces: Vec<ClefPromptPiece<'codec>>,
    pub option_request_indices: Vec<usize>,
}
