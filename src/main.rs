use anyhow::Result;
use kyro::distributed::DistributedContext;
use kyro::model::loader::{LoadedModel, ModelLoader};
use kyro::scheduler::block_manager::BlockManager;
use kyro::scheduler::continuous_batching::Scheduler;
use kyro::worker::Worker;
use std::sync::Arc;
use tokio::sync::{Mutex, Notify};
use tracing::{info, Level};
use tracing_subscriber::FmtSubscriber;

/// Boots the Kyro engine: initializes logging, loads the model, starts the
/// worker loop (wired to the shared readiness flag), and serves the API.
#[tokio::main]
async fn main() -> Result<()> {
    // Initialize logging
    let subscriber = FmtSubscriber::builder()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env().add_directive(Level::INFO.into()),
        )
        .finish();
    tracing::subscriber::set_global_default(subscriber)?;

    info!("Starting Kyro LLM Engine...");

    // 1. Hardware detection
    let device = kyro::device::get_device()?;
    info!("Using device: {:?}", device);

    // 2. Initialize Distributed Context, Block Manager, Scheduler, and Metrics
    let dist = Arc::new(DistributedContext::new());
    info!(
        "Distributed context initialized (Rank: {}, World Size: {})",
        dist.rank, dist.world_size
    );

    let notify = Arc::new(Notify::new());

    let registry = Arc::new(prometheus::Registry::new());
    let metrics = kyro::metrics::EngineMetrics::new(&registry)?;
    info!("Scheduler and Metrics initialized.");

    // 3. Centralized, validated configuration
    let config = kyro::config::AppConfig::from_env_and_args()?;
    info!("Configuration: {:?}", config);

    // 3b. Optional OTLP tracing (compiled in with the `otlp` feature)
    #[cfg(feature = "otlp")]
    let tracing_provider = match &config.otlp_endpoint {
        Some(endpoint) => {
            let provider = kyro::telemetry::init(endpoint, &config.model_name)?;
            info!("OTLP tracing enabled (endpoint: {})", endpoint);
            Some(provider)
        }
        None => {
            info!("No OTLP endpoint configured; distributed tracing disabled.");
            None
        }
    };
    #[cfg(not(feature = "otlp"))]
    if config.otlp_endpoint.is_some() {
        info!("OTLP endpoint configured but the otlp feature is not enabled; ignoring.");
    }

    let tokenizer_path = config.tokenizer_path.clone();
    let tokenizer = match &tokenizer_path {
        Some(path) => {
            let tok = kyro::api::tokenizer::LuminaTokenizer::from_file(path)
                .map_err(|e| anyhow::anyhow!("Failed to load tokenizer from {}: {}", path, e))?;
            info!("Tokenizer loaded from {}", path);
            Some(Arc::new(tok))
        }
        None => {
            info!("No tokenizer path configured; raw token IDs will be returned.");
            None
        }
    };

    // 4. Load model through ModelLoader when a path is configured; otherwise use the dummy model.
    let planner_config = match &config.model_path {
        Some(path) => {
            let path = std::path::Path::new(path);
            if path.is_dir() {
                kyro::model::config::LlamaConfig::from_file(path.join("config.json")).ok()
            } else {
                None
            }
        }
        None if config.allow_dummy_model => Some(kyro::model::config::LlamaConfig::llama_7b()),
        _ => None,
    }
    .unwrap_or_else(kyro::model::config::LlamaConfig::llama_7b);

    let loaded_model = match &config.model_path {
        Some(path) => {
            let loader = ModelLoader::new(path)
                .map_err(|e| anyhow::anyhow!("Invalid model path '{}': {}", path, e))?;
            let model = loader
                .load(&device, dist)
                .map_err(|e| anyhow::anyhow!("Failed to load model from '{}': {}", path, e))?;
            info!("Model loaded from {}", path);
            model
        }
        None if config.allow_dummy_model => {
            info!("No model path configured; running with dummy model (development only).");
            let cfg = kyro::model::config::LlamaConfig::llama_7b();
            LoadedModel::Standard(kyro::model::llama::LlamaModel::dummy(&cfg)?)
        }
        None => {
            anyhow::bail!(
                "no model path configured; set KYRO_MODEL_PATH or explicitly enable \
                 KYRO_ALLOW_DUMMY_MODEL=true for development"
            );
        }
    };

    if let Some(tokenizer) = &tokenizer {
        tokenizer
            .validate_against_config(&planner_config)
            .map_err(|e| anyhow::anyhow!("tokenizer/model mismatch: {}", e))?;
        info!("Tokenizer validated against model configuration");
    }

    let planner = kyro::memory_planner::MemoryPlanner::from_llama_config(
        &planner_config,
        16,
        2,
        config.total_memory_bytes,
        config.reserved_memory_bytes,
        config.kv_safety_watermark,
    );
    info!(
        "KV memory planner: {} blocks (~{} bytes)",
        planner.max_gpu_blocks(),
        planner.estimated_capacity_bytes()
    );
    let block_manager = BlockManager::from_planner(planner, 256);
    let scheduler_cfg = kyro::scheduler::continuous_batching::SchedulerConfig {
        kv_safety_watermark: config.kv_safety_watermark,
        ..Default::default()
    };
    let scheduler = Arc::new(Mutex::new(Scheduler::new(block_manager, scheduler_cfg)));

    // 5. Start Worker Loop. The worker owns the readiness transition: it sets
    // the flag only after successful warm-up and clears it on every exit path.
    let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut worker = Worker::new(loaded_model, scheduler.clone(), device, metrics.clone())
        .with_ready(ready.clone());
    let worker_notify = notify.clone();
    tokio::spawn(async move {
        if let Err(e) = worker.run_loop(worker_notify).await {
            tracing::error!("Worker loop failed: {:?}", e);
        }
    });

    // 6. Start API Server
    let registry_arc = registry.clone();
    let app_state = Arc::new(
        kyro::api::openai::AppState::new(scheduler, notify, tokenizer, config.model_name.clone())
            .with_metrics(metrics.clone(), registry_arc.clone())
            .with_limits(
                config.max_tokens_cap,
                config.max_prompt_bytes,
                config.max_messages,
            )
            .with_token_channel_capacity(config.token_channel_capacity)
            .with_readiness(ready)
            .with_timeout(std::time::Duration::from_secs(config.request_timeout_secs))
            .with_auth(config.auth.clone()),
    );
    let app = kyro::api::openai::app(app_state);
    let addr = format!("{}:{}", config.host, config.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    info!("Kyro API serving on http://{}", addr);

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
            info!("Shutdown signal received; draining in-flight requests");
        })
        .await?;

    #[cfg(feature = "otlp")]
    if let Some(provider) = tracing_provider {
        provider.shutdown()?;
    }

    Ok(())
}
