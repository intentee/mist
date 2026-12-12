use serde_json::Value;

use crate::http_test_client_error::HttpTestClientError;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ServerSentData {
    Done,
    Json { value: Value },
}

impl ServerSentData {
    pub(crate) fn parse_event_stream(bytes: Vec<u8>) -> Result<Vec<Self>, HttpTestClientError> {
        let event_stream =
            String::from_utf8(bytes).map_err(HttpTestClientError::ResponseBodyNotUtf8)?;

        event_stream
            .split_terminator("\n\n")
            .map(|block| {
                block
                    .strip_prefix("data: ")
                    .ok_or_else(|| HttpTestClientError::EventNotData {
                        block: block.to_owned(),
                    })
                    .and_then(|data| match data {
                        "[DONE]" => Ok(Self::Done),
                        json => serde_json::from_str(json)
                            .map(|value| Self::Json { value })
                            .map_err(HttpTestClientError::EventDataNotJson),
                    })
            })
            .collect()
    }
}
