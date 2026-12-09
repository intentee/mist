use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::AtomicU32;
use std::sync::atomic::Ordering;
use std::time::Duration;
use std::time::Instant;

use futures_util::TryFutureExt;
use futures_util::future;
use http_body_util::BodyExt;
use http_body_util::Collected;
use http_body_util::Full;
use hyper::Method;
use hyper::Request;
use hyper::Response;
use hyper::StatusCode;
use hyper::body::Bytes;
use hyper::body::Incoming;
use hyper::client::conn::http1;
use hyper::client::conn::http1::SendRequest;
use hyper::header::CONNECTION;
use hyper::header::CONTENT_TYPE;
use hyper::header::HOST;
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tokio::net::TcpStream;
use tokio::task::JoinSet;

use crate::bench_api::BenchApi;
use crate::closed_loop_timings::ClosedLoopTimings;
use crate::mist_bench_command_error::MistBenchCommandError;
use crate::seeded_prompts::SeededPrompts;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedLoop {
    pub api: BenchApi,
    pub address: SocketAddr,
    pub prompts: SeededPrompts,
    pub requested_output_token_count: NonZeroU32,
    pub concurrency: NonZeroU32,
    pub measured_request_count: NonZeroU32,
}

impl ClosedLoop {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a request that cannot be exchanged with the server or whose response does not generate the requested tokens.
    pub async fn run(&self) -> Result<ClosedLoopTimings, MistBenchCommandError> {
        self.send(self.measured_request_count.get()).await?;

        let next_prompt_index = Arc::new(AtomicU32::new(0));
        let started = Instant::now();
        let mut workers = JoinSet::new();

        for _ in 0..self.concurrency.get() {
            let closed_loop = self.clone();
            let next_prompt_index = Arc::clone(&next_prompt_index);

            workers.spawn(async move { closed_loop.run_client(&next_prompt_index).await });
        }

        workers
            .join_all()
            .await
            .into_iter()
            .collect::<Result<Vec<Vec<Duration>>, MistBenchCommandError>>()
            .map(|latencies_per_worker| {
                ClosedLoopTimings::of_unsorted_latencies(
                    started.elapsed(),
                    latencies_per_worker.concat(),
                )
            })
    }

    fn check_response(&self, status: StatusCode, body: Bytes) -> Result<(), MistBenchCommandError> {
        if status == StatusCode::OK {
            match serde_json::from_slice::<Value>(&body) {
                Ok(response_body) => self.api.ensure_generated_token_count_matches_requested(
                    response_body,
                    self.requested_output_token_count,
                ),
                Err(source) => Err(MistBenchCommandError::ResponseBodyNotJson { source, body }),
            }
        } else {
            let status = status.as_u16();

            Err(MistBenchCommandError::ResponseStatusNotOk { status, body })
        }
    }

    fn request(&self, prompt_index: u32) -> Result<Request<Full<Bytes>>, MistBenchCommandError> {
        Request::builder()
            .method(Method::POST)
            .uri(self.api.request_path())
            .header(HOST, self.address.to_string())
            .header(CONTENT_TYPE, "application/json")
            .header(CONNECTION, "close")
            .body(Full::new(Bytes::from(
                self.api
                    .request_body(
                        &self.prompts.prompt_token_ids(prompt_index),
                        self.requested_output_token_count,
                    )
                    .to_string(),
            )))
            .map_err(MistBenchCommandError::RequestNotBuildable)
    }

    async fn run_client(
        &self,
        next_prompt_index: &AtomicU32,
    ) -> Result<Vec<Duration>, MistBenchCommandError> {
        let mut latencies = Vec::new();

        loop {
            let prompt_index = next_prompt_index.fetch_add(1, Ordering::Relaxed);

            if prompt_index >= self.measured_request_count.get() {
                return Ok(latencies);
            }

            let started = Instant::now();

            self.send(prompt_index).await?;
            latencies.push(started.elapsed());
        }
    }

    async fn send(&self, prompt_index: u32) -> Result<(), MistBenchCommandError> {
        TcpStream::connect(self.address)
            .map_err(MistBenchCommandError::TcpConnectionNotEstablished)
            .and_then(|tcp_stream| {
                http1::handshake(TokioIo::new(tcp_stream))
                    .map_err(MistBenchCommandError::HttpConnectionNotEstablished)
            })
            .and_then(|(request_sender, connection)| {
                future::try_join(
                    connection.map_err(MistBenchCommandError::HttpConnectionFailedAfterHandshake),
                    self.send_over_connection(request_sender, prompt_index),
                )
            })
            .map_ok(|((), ())| ())
            .await
    }

    async fn send_over_connection(
        &self,
        mut request_sender: SendRequest<Full<Bytes>>,
        prompt_index: u32,
    ) -> Result<(), MistBenchCommandError> {
        future::ready(self.request(prompt_index))
            .and_then(move |request| {
                request_sender
                    .send_request(request)
                    .map_err(MistBenchCommandError::RequestNotExchanged)
            })
            .and_then(|response: Response<Incoming>| {
                let status = response.status();

                response
                    .into_body()
                    .collect()
                    .map_err(MistBenchCommandError::ResponseBodyNotReceived)
                    .and_then(move |collected: Collected<Bytes>| {
                        future::ready(self.check_response(status, collected.to_bytes()))
                    })
            })
            .await
    }
}
