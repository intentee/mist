use std::mem;
use std::time::Duration;
use std::time::Instant;

use hyper::body::Bytes;
use serde_json::Value;

use crate::mist_bench_command_error::MistBenchCommandError;
use crate::request_timing::RequestTiming;

/// Incrementally parses `OpenAI` `/v1/completions` SSE `data:` events to capture TTFT, ITL, and final usage counts.
#[derive(Debug)]
pub struct OpenAiCompletionsSseTracker {
    started_at: Instant,
    buffer: Vec<u8>,
    first_token_at: Option<Instant>,
    previous_token_at: Option<Instant>,
    inter_token_latencies: Vec<Duration>,
    usage_completion_tokens: Option<u64>,
    saw_done: bool,
}

impl OpenAiCompletionsSseTracker {
    #[must_use]
    pub const fn new(started_at: Instant) -> Self {
        Self {
            started_at,
            buffer: Vec::new(),
            first_token_at: None,
            previous_token_at: None,
            inter_token_latencies: Vec::new(),
            usage_completion_tokens: None,
            saw_done: false,
        }
    }

    /// Finalizes the stream after EOF and verifies completion token count.
    ///
    /// # Errors
    ///
    /// Returns [`MistBenchCommandError`] if the stream lacked `[DONE]`, lacked usage, or mismatched token count.
    pub fn finish(
        mut self,
        requested_output_token_count: u32,
        finished_at: Instant,
    ) -> Result<RequestTiming, MistBenchCommandError> {
        if !self.buffer.is_empty() {
            let remaining = mem::take(&mut self.buffer);
            self.process_line(&remaining, finished_at)?;
        }
        if !self.saw_done {
            return Err(MistBenchCommandError::StreamEndedWithoutDone);
        }
        let generated_token_count = self
            .usage_completion_tokens
            .ok_or(MistBenchCommandError::StreamEndedWithoutUsage)?;
        if generated_token_count != u64::from(requested_output_token_count) {
            return Err(MistBenchCommandError::GeneratedTokenCountMismatch {
                generated_token_count,
                requested_output_token_count,
            });
        }
        Ok(RequestTiming {
            total_latency: finished_at.saturating_duration_since(self.started_at),
            time_to_first_token: self
                .first_token_at
                .map(|first| first.saturating_duration_since(self.started_at)),
            inter_token_latencies: self.inter_token_latencies,
        })
    }

    /// Feeds a received HTTP body chunk into the SSE parser.
    ///
    /// # Errors
    ///
    /// Returns [`MistBenchCommandError::ResponseBodyNotJson`] if a `data:` payload is not valid JSON.
    pub fn push_chunk(
        &mut self,
        chunk: &[u8],
        received_at: Instant,
    ) -> Result<(), MistBenchCommandError> {
        self.buffer.extend_from_slice(chunk);
        while let Some(newline_pos) = self.buffer.iter().position(|&byte| byte == b'\n') {
            let line: Vec<u8> = self.buffer.drain(..=newline_pos).collect();
            self.process_line(&line, received_at)?;
        }
        Ok(())
    }

    fn process_line(
        &mut self,
        raw_line: &[u8],
        received_at: Instant,
    ) -> Result<(), MistBenchCommandError> {
        let without_newline = raw_line.strip_suffix(b"\n").unwrap_or(raw_line);
        let trimmed = without_newline
            .strip_suffix(b"\r")
            .unwrap_or(without_newline);
        let Some(after_prefix) = trimmed.strip_prefix(b"data:") else {
            return Ok(());
        };
        let payload = after_prefix.strip_prefix(b" ").unwrap_or(after_prefix);
        if payload == b"[DONE]" {
            self.saw_done = true;
            return Ok(());
        }
        let value: Value = serde_json::from_slice(payload).map_err(|source| {
            MistBenchCommandError::ResponseBodyNotJson {
                source,
                body: Bytes::copy_from_slice(payload),
            }
        })?;
        if let Some(count) = value
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
        {
            self.usage_completion_tokens = Some(count);
        }
        let has_token_piece = value
            .pointer("/choices/0/text")
            .and_then(Value::as_str)
            .is_some_and(|text| !text.is_empty());
        if has_token_piece {
            if let Some(previous) = self.previous_token_at {
                self.inter_token_latencies
                    .push(received_at.saturating_duration_since(previous));
            } else {
                self.first_token_at = Some(received_at);
            }
            self.previous_token_at = Some(received_at);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;
    use std::time::Instant;

    use super::OpenAiCompletionsSseTracker;
    use crate::mist_bench_command_error::MistBenchCommandError;

    #[test]
    fn tracks_ttft_itl_and_usage_across_split_chunks() {
        let start = Instant::now();
        let mut tracker = OpenAiCompletionsSseTracker::new(start);
        tracker
            .push_chunk(
                b": keepalive\ndata: {\"choices\":[{\"text\":\"hi\"}]}\r\n\n",
                start + Duration::from_millis(10),
            )
            .unwrap();
        tracker
            .push_chunk(
                b"data:{\"choices\":[{\"text\":\"!\"}]}\n",
                start + Duration::from_millis(15),
            )
            .unwrap();
        tracker
            .push_chunk(
                b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":2}}\ndata: [DONE]",
                start + Duration::from_millis(20),
            )
            .unwrap();
        let timing = tracker
            .finish(2, start + Duration::from_millis(20))
            .unwrap();
        assert_eq!(timing.time_to_first_token, Some(Duration::from_millis(10)));
        assert_eq!(timing.inter_token_latencies, vec![Duration::from_millis(5)]);
        assert_eq!(timing.total_latency, Duration::from_millis(20));
    }

    #[test]
    fn rejects_invalid_json_missing_done_missing_usage_and_count_mismatch() {
        let start = Instant::now();
        let mut bad_json = OpenAiCompletionsSseTracker::new(start);
        assert!(matches!(
            bad_json.push_chunk(b"data: not-json\n", start),
            Err(MistBenchCommandError::ResponseBodyNotJson { .. })
        ));

        let mut bad_trailing = OpenAiCompletionsSseTracker::new(start);
        bad_trailing.push_chunk(b"data: not-json", start).unwrap();
        assert!(matches!(
            bad_trailing.finish(1, start),
            Err(MistBenchCommandError::ResponseBodyNotJson { .. })
        ));

        let no_done = OpenAiCompletionsSseTracker::new(start);
        assert!(matches!(
            no_done.finish(1, start),
            Err(MistBenchCommandError::StreamEndedWithoutDone)
        ));

        let mut no_usage = OpenAiCompletionsSseTracker::new(start);
        no_usage.push_chunk(b"data: [DONE]\n", start).unwrap();
        assert!(matches!(
            no_usage.finish(1, start),
            Err(MistBenchCommandError::StreamEndedWithoutUsage)
        ));

        let mut wrong_count = OpenAiCompletionsSseTracker::new(start);
        wrong_count
            .push_chunk(
                b"data: {\"choices\":[],\"usage\":{\"completion_tokens\":1}}\ndata: [DONE]\n",
                start,
            )
            .unwrap();
        assert!(matches!(
            wrong_count.finish(2, start),
            Err(MistBenchCommandError::GeneratedTokenCountMismatch {
                generated_token_count: 1,
                requested_output_token_count: 2
            })
        ));
    }
}
