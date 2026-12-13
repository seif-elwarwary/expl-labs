use crate::model::{decode_token, encode_prompt, TinyLlamaModel};
use crate::scheduler::{
    ContinuousPagedEngine, InferenceRequest, SchedulerConfig, StreamEvent,
};
use anyhow::Result;
use axum::extract::State;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::routing::{get, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use serde::Deserialize;
use serde_json::json;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::{mpsc, watch};

struct ServerState {
    engine: Arc<Mutex<ContinuousPagedEngine>>,
    next_id: AtomicU64,
}

#[derive(Debug, Deserialize)]
struct CompletionReq {
    prompt: String,
    #[serde(default = "default_max_tokens")]
    max_tokens: usize,
}

fn default_max_tokens() -> usize {
    16
}

struct CancelOnDrop {
    req_id: u64,
    finished: bool,
    engine: Arc<Mutex<ContinuousPagedEngine>>,
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.finished {
            if let Ok(mut eng) = self.engine.lock() {
                eng.cancel_request(self.req_id);
            }
        }
    }
}

async fn completions_sse(
    State(state): State<Arc<ServerState>>,
    Json(payload): Json<CompletionReq>,
) -> Sse<impl Stream<Item = Result<SseEvent, Infallible>>> {
    let req_id = state.next_id.fetch_add(1, Ordering::Relaxed);
    let (tx, mut rx) = mpsc::unbounded_channel();
    let req = InferenceRequest {
        id: req_id,
        prompt_tokens: encode_prompt(&payload.prompt),
        max_new_tokens: payload.max_tokens.clamp(1, 128),
        arrived_at: Instant::now(),
    };
    {
        let mut eng = state.engine.lock().unwrap();
        eng.submit(req, Some(tx));
    }

    let engine_for_guard = Arc::clone(&state.engine);
    let stream = async_stream::stream! {
        let mut guard = CancelOnDrop {
            req_id,
            finished: false,
            engine: engine_for_guard,
        };
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Token { token, .. } => {
                    let body = json!({
                        "id": format!("cmpl-{req_id}"),
                        "object": "text_completion",
                        "choices": [{ "text": decode_token(token), "token_id": token, "index": 0 }]
                    });
                    yield Ok(SseEvent::default().data(body.to_string()));
                }
                StreamEvent::Finished { .. } => {
                    guard.finished = true;
                    yield Ok(SseEvent::default().data("[DONE]"));
                    break;
                }
                StreamEvent::Cancelled => {
                    guard.finished = true;
                    break;
                }
            }
        }
    };

    Sse::new(stream)
}

async fn metrics_prometheus(State(state): State<Arc<ServerState>>) -> String {
    let snap = state.engine.lock().unwrap().metrics_snapshot();
    let hit_rate = if snap.block_stats.prefix_cache_lookups == 0 {
        0.0
    } else {
        snap.block_stats.prefix_cache_hits as f64 / snap.block_stats.prefix_cache_lookups as f64
    };
    format!(
        "# TYPE inference_waiting_queue gauge\n\
         inference_waiting_queue {}\n\
         # TYPE inference_running_batch gauge\n\
         inference_running_batch {}\n\
         # TYPE inference_completed_requests_total counter\n\
         inference_completed_requests_total {}\n\
         # TYPE inference_cancelled_requests_total counter\n\
         inference_cancelled_requests_total {}\n\
         # TYPE inference_kv_utilization_pct gauge\n\
         inference_kv_utilization_pct {:.2}\n\
         # TYPE inference_kv_fragmentation_pct gauge\n\
         inference_kv_fragmentation_pct {:.2}\n\
         # TYPE inference_prefix_cache_hit_rate gauge\n\
         inference_prefix_cache_hit_rate {:.4}\n",
        snap.waiting_queue,
        snap.running_batch,
        snap.completed_requests,
        snap.cancelled_requests,
        snap.block_stats.utilization_pct,
        snap.block_stats.fragmentation_pct,
        hit_rate
    )
}

/// Start the OpenAI-compatible SSE streaming server and background iteration-level scheduler loop.
pub async fn start_server(
    bind_addr: SocketAddr,
    model: Arc<TinyLlamaModel>,
    cfg: SchedulerConfig,
) -> Result<(SocketAddr, Arc<Mutex<ContinuousPagedEngine>>, watch::Sender<bool>)> {
    let engine = Arc::new(Mutex::new(ContinuousPagedEngine::new(model, cfg)));
    let state = Arc::new(ServerState {
        engine: Arc::clone(&engine),
        next_id: AtomicU64::new(1),
    });

    let (stop_tx, mut stop_rx) = watch::channel(false);

    // Background iteration-level scheduler loop
    let eng_loop = Arc::clone(&engine);
    let loop_stop = stop_rx.clone();
    tokio::spawn(async move {
        loop {
            if *loop_stop.borrow() {
                break;
            }
            let idle = {
                let mut eng = eng_loop.lock().unwrap();
                if eng.is_idle() {
                    true
                } else {
                    let _ = eng.step();
                    false
                }
            };
            if idle {
                tokio::time::sleep(Duration::from_millis(2)).await;
            } else {
                tokio::task::yield_now().await;
            }
        }
    });

    let app = Router::new()
        .route("/v1/completions", post(completions_sse))
        .route("/metrics", get(metrics_prometheus))
        .with_state(state);

    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;

    tokio::spawn(async move {
        let _ = axum::serve(listener, app)
            .with_graceful_shutdown(async move {
                let _ = stop_rx.changed().await;
            })
            .await;
    });

    Ok((local_addr, engine, stop_tx))
}
