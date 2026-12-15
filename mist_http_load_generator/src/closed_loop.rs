use std::net::SocketAddr;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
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
use crate::concurrent_decision_load::ConcurrentDecisionLoad;
use crate::mist_bench_command_error::MistBenchCommandError;
use crate::openai_completions_sse_tracker::OpenAiCompletionsSseTracker;
use crate::request_timing::RequestTiming;
use crate::seeded_prompts::SeededPrompts;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedLoop {
    pub api: BenchApi,
    pub address: SocketAddr,
    pub prompts: SeededPrompts,
    pub requested_output_token_count: NonZeroU32,
    pub concurrency: NonZeroU32,
    pub measured_request_count: NonZeroU32,
    pub concurrent_decision_load: Option<ConcurrentDecisionLoad>,
}

impl ClosedLoop {
    /// # Errors
    ///
    /// Returns the [`MistBenchCommandError`] of a request that cannot be exchanged with the server or whose response does not generate the requested tokens.
    pub async fn run(&self) -> Result<ClosedLoopTimings, MistBenchCommandError> {
        let _: RequestTiming = self
            .send(&self.api, self.measured_request_count.get())
            .await?;

        let next_prompt_index = Arc::new(AtomicU32::new(0));
        let primary_workers_running = Arc::new(AtomicBool::new(true));
        let started = Instant::now();
        let mut decision_workers = JoinSet::new();
        if let Some(ConcurrentDecisionLoad { worker_count, api }) = &self.concurrent_decision_load {
            let next_decision_index = Arc::new(AtomicU32::new(0));
            for _ in 0..worker_count.get() {
                let closed_loop = self.clone();
                let decision_api = api.clone();
                let running = Arc::clone(&primary_workers_running);
                let index_counter = Arc::clone(&next_decision_index);
                decision_workers.spawn(async move {
                    closed_loop
                        .run_decision_worker(&decision_api, &running, &index_counter)
                        .await
                });
            }
        }

        let mut workers = JoinSet::new();

        for _ in 0..self.concurrency.get() {
            let closed_loop = self.clone();
            let next_prompt_index = Arc::clone(&next_prompt_index);

            workers.spawn(async move { closed_loop.run_client(&next_prompt_index).await });
        }

        let worker_results = workers
            .join_all()
            .await
            .into_iter()
            .collect::<Result<Vec<Vec<RequestTiming>>, MistBenchCommandError>>();
        let measured_duration = started.elapsed();
        primary_workers_running.store(false, Ordering::Relaxed);
        let decision_results = decision_workers
            .join_all()
            .await
            .into_iter()
            .collect::<Result<Vec<Vec<Duration>>, MistBenchCommandError>>();
        let decision_window_duration = started.elapsed();

        worker_results.and_then(|timings_per_worker| {
            decision_results.map(|decisions_per_worker| {
                ClosedLoopTimings::of_request_timings(
                    measured_duration,
                    decision_window_duration,
                    timings_per_worker.concat(),
                    decisions_per_worker.concat(),
                )
            })
        })
    }

    fn check_response(
        &self,
        api: &BenchApi,
        status: StatusCode,
        body: Bytes,
    ) -> Result<(), MistBenchCommandError> {
        if status == StatusCode::OK {
            match serde_json::from_slice::<Value>(&body) {
                Ok(response_body) => api.ensure_response_output_count_matches_requested(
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

    fn request(
        &self,
        api: &BenchApi,
        prompt_index: u32,
    ) -> Result<Request<Full<Bytes>>, MistBenchCommandError> {
        Request::builder()
            .method(Method::POST)
            .uri(api.request_path())
            .header(HOST, self.address.to_string())
            .header(CONTENT_TYPE, "application/json")
            .header(CONNECTION, "close")
            .body(Full::new(Bytes::from(
                api.request_body(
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
    ) -> Result<Vec<RequestTiming>, MistBenchCommandError> {
        let mut timings = Vec::new();

        loop {
            let prompt_index = next_prompt_index.fetch_add(1, Ordering::Relaxed);

            if prompt_index >= self.measured_request_count.get() {
                return Ok(timings);
            }

            timings.push(self.send(&self.api, prompt_index).await?);
        }
    }

    async fn run_decision_worker(
        &self,
        decision_api: &BenchApi,
        primary_workers_running: &AtomicBool,
        next_decision_index: &AtomicU32,
    ) -> Result<Vec<Duration>, MistBenchCommandError> {
        let mut latencies = Vec::new();
        while primary_workers_running.load(Ordering::Relaxed) {
            let index = next_decision_index.fetch_add(1, Ordering::Relaxed);
            let timing = self.send(decision_api, index).await?;
            latencies.push(timing.total_latency);
        }
        Ok(latencies)
    }

    async fn send(
        &self,
        api: &BenchApi,
        prompt_index: u32,
    ) -> Result<RequestTiming, MistBenchCommandError> {
        TcpStream::connect(self.address)
            .map_err(MistBenchCommandError::TcpConnectionNotEstablished)
            .and_then(|tcp_stream| {
                http1::handshake(TokioIo::new(tcp_stream))
                    .map_err(MistBenchCommandError::HttpConnectionNotEstablished)
            })
            .and_then(|(request_sender, connection)| {
                future::try_join(
                    connection.map_err(MistBenchCommandError::HttpConnectionFailedAfterHandshake),
                    self.send_over_connection(api, request_sender, prompt_index),
                )
            })
            .map_ok(|((), timing)| timing)
            .await
    }

    async fn send_over_connection(
        &self,
        api: &BenchApi,
        mut request_sender: SendRequest<Full<Bytes>>,
        prompt_index: u32,
    ) -> Result<RequestTiming, MistBenchCommandError> {
        let started = Instant::now();
        future::ready(self.request(api, prompt_index))
            .and_then(move |request| {
                request_sender
                    .send_request(request)
                    .map_err(MistBenchCommandError::RequestNotExchanged)
            })
            .and_then(move |response: Response<Incoming>| async move {
                let status = response.status();
                if status == StatusCode::OK && api.is_streaming() {
                    let mut body = response.into_body();
                    let mut tracker = OpenAiCompletionsSseTracker::new(started);
                    while let Some(frame_result) = body.frame().await {
                        frame_result
                            .map_err(MistBenchCommandError::ResponseBodyNotReceived)
                            .and_then(|frame| {
                                frame
                                    .data_ref()
                                    .map_or(Ok(()), |data| tracker.push_chunk(data, Instant::now()))
                            })?;
                    }
                    tracker.finish(self.requested_output_token_count.get(), Instant::now())
                } else {
                    response
                        .into_body()
                        .collect()
                        .map_err(MistBenchCommandError::ResponseBodyNotReceived)
                        .and_then(move |collected: Collected<Bytes>| {
                            future::ready(
                                self.check_response(api, status, collected.to_bytes())
                                    .map(|()| RequestTiming {
                                        total_latency: started.elapsed(),
                                        time_to_first_token: None,
                                        inter_token_latencies: Vec::new(),
                                    }),
                            )
                        })
                        .await
                }
            })
            .await
    }
}
