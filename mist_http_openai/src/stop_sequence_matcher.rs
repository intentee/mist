use std::mem;

use crate::stop_sequence_match::StopSequenceMatch;

#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StopSequenceMatcher {
    stop_sequences: Vec<String>,
    max_holdback_bytes: usize,
    pending: String,
}

impl StopSequenceMatcher {
    #[must_use]
    pub fn new(stop_sequences: Vec<String>) -> Self {
        let max_holdback_bytes = stop_sequences
            .iter()
            .map(|sequence| sequence.len().saturating_sub(1))
            .max()
            .unwrap_or(0);

        Self {
            stop_sequences,
            max_holdback_bytes,
            pending: String::new(),
        }
    }

    #[must_use]
    pub fn finish(self) -> String {
        self.pending
    }

    #[must_use]
    pub fn flush_pending(&mut self) -> String {
        mem::take(&mut self.pending)
    }

    #[must_use]
    pub const fn has_stop_sequences(&self) -> bool {
        !self.stop_sequences.is_empty()
    }

    #[must_use]
    pub fn push(&mut self, text: &str) -> StopSequenceMatch {
        if self.stop_sequences.is_empty() {
            return StopSequenceMatch::Continue {
                emitted_text: text.to_owned(),
            };
        }

        self.pending.push_str(text);

        let earliest_match = self
            .stop_sequences
            .iter()
            .filter_map(|sequence| self.pending.find(sequence.as_str()))
            .min();

        if let Some(match_start) = earliest_match {
            let prefix_before_stop = self
                .pending
                .get(..match_start)
                .unwrap_or_default()
                .to_owned();

            self.pending.clear();

            return StopSequenceMatch::Stopped { prefix_before_stop };
        }

        let mut emit_end = self.pending.len().saturating_sub(self.max_holdback_bytes);

        while emit_end > 0 && !self.pending.is_char_boundary(emit_end) {
            emit_end = emit_end.saturating_sub(1);
        }

        let emitted_text = self.pending.get(..emit_end).unwrap_or_default().to_owned();
        let remaining = self.pending.get(emit_end..).unwrap_or_default().to_owned();

        self.pending = remaining;

        StopSequenceMatch::Continue { emitted_text }
    }
}

#[cfg(test)]
mod tests {
    use super::StopSequenceMatcher;
    use crate::stop_sequence_match::StopSequenceMatch;

    #[test]
    fn stop_sequence_split_across_chunks_truncates_at_earliest_match() {
        let mut matcher = StopSequenceMatcher::new(vec!["STOP".to_owned(), "END".to_owned()]);

        assert_eq!(
            matcher.push("hi ST"),
            StopSequenceMatch::Continue {
                emitted_text: "hi".to_owned()
            }
        );
        assert_eq!(
            matcher.push("OP tail"),
            StopSequenceMatch::Stopped {
                prefix_before_stop: " ".to_owned()
            }
        );
    }

    #[test]
    fn multibyte_holdback_respects_utf8_char_boundaries_and_flushes_at_finish() {
        let mut matcher = StopSequenceMatcher::new(vec!["STOP".to_owned()]);

        assert_eq!(
            matcher.push("aébc"),
            StopSequenceMatch::Continue {
                emitted_text: "a".to_owned()
            }
        );
        assert_eq!(matcher.finish(), "ébc");
    }

    #[test]
    fn flush_pending_drains_held_back_text_without_losing_order() {
        let mut matcher = StopSequenceMatcher::new(vec!["STOP".to_owned()]);

        assert_eq!(
            matcher.push("ok!"),
            StopSequenceMatch::Continue {
                emitted_text: String::new()
            }
        );
        assert_eq!(matcher.flush_pending(), "ok!");
        assert_eq!(matcher.finish(), "");
    }
}
