use anyhow::{bail, Result};

/// Runtime deployment profile. Production enables fail-closed checks that are
/// deliberately relaxed for local development and tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeploymentMode {
    Development,
    Production,
}

/// Authentication boundary configuration.
///
/// Kyro supports either built-in bearer API keys (stored as SHA-256 hashes) or
/// an explicitly trusted authenticated gateway. Production startup requires one
/// of the two; development defaults to unauthenticated for local use.
#[derive(Debug, Clone, Default)]
pub struct AuthConfig {
    /// Lowercase hex SHA-256 digests of accepted bearer tokens.
    pub api_key_hashes: Vec<String>,
    /// Operator acknowledgement that a trusted, authenticating gateway fronts
    /// Kyro and that the inference port is not directly reachable.
    pub trust_gateway: bool,
}

impl AuthConfig {
    pub fn enabled(&self) -> bool {
        !self.api_key_hashes.is_empty()
    }
}

/// Centralized, validated server configuration.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub model_path: Option<String>,
    pub tokenizer_path: Option<String>,
    pub model_name: String,
    pub host: String,
    pub port: u16,
    /// Maximum allowed max_tokens per request.
    pub max_tokens_cap: usize,
    /// Maximum accepted prompt length in bytes.
    pub max_prompt_bytes: usize,
    /// Maximum number of messages per request.
    pub max_messages: usize,
    /// Per-request timeout for non-streaming completions.
    pub request_timeout_secs: u64,
    /// Bounded per-request token channel capacity. Slow consumers that fill
    /// the channel are cancelled instead of growing memory without limit.
    pub token_channel_capacity: usize,
    /// Total device/host memory budget used by the KV memory planner.
    pub total_memory_bytes: u64,
    /// Memory reserved for model weights, activations, and runtime overhead.
    pub reserved_memory_bytes: u64,
    /// Fraction of KV blocks that admission keeps free as headroom.
    pub kv_safety_watermark: f64,
    /// OpenTelemetry collector endpoint (e.g. http://localhost:4317).
    pub otlp_endpoint: Option<String>,
    /// Deployment profile controlling fail-closed startup checks.
    pub deployment_mode: DeploymentMode,
    /// Permit the dummy model and synthetic token IDs. Only valid in
    /// development mode; production always rejects it.
    pub allow_dummy_model: bool,
    /// Authentication boundary configuration.
    pub auth: AuthConfig,
}

impl AppConfig {
    pub fn from_env_and_args() -> Result<Self> {
        let model_path =
            arg_value("--model-path").or_else(|| std::env::var("KYRO_MODEL_PATH").ok());
        let tokenizer_path =
            arg_value("--tokenizer-path").or_else(|| std::env::var("KYRO_TOKENIZER_PATH").ok());
        let model_name = arg_value("--model-name")
            .or_else(|| std::env::var("KYRO_MODEL_NAME").ok())
            .unwrap_or_else(|| "kyro".to_string());
        let host = arg_value("--host")
            .or_else(|| std::env::var("KYRO_HOST").ok())
            .unwrap_or_else(|| "0.0.0.0".to_string());
        let port = match arg_value("--port").or_else(|| std::env::var("KYRO_PORT").ok()) {
            Some(p) => p
                .parse::<u16>()
                .map_err(|_| anyhow::anyhow!("invalid port value: {:?}", p))?,
            None => 3000,
        };
        let otlp_endpoint =
            arg_value("--otlp-endpoint").or_else(|| std::env::var("KYRO_OTLP_ENDPOINT").ok());

        let deployment_mode = match arg_value("--env")
            .or_else(|| std::env::var("KYRO_ENV").ok())
            .or_else(|| std::env::var("KYRO_DEPLOYMENT_MODE").ok())
            .unwrap_or_else(|| "development".to_string())
            .to_ascii_lowercase()
            .as_str()
        {
            "production" | "prod" => DeploymentMode::Production,
            "development" | "dev" | "test" => DeploymentMode::Development,
            other => bail!(
                "invalid deployment mode {:?}; expected development or production",
                other
            ),
        };

        let auth = AuthConfig {
            api_key_hashes: parse_api_key_hashes()?,
            trust_gateway: parse_env_bool("KYRO_TRUSTED_GATEWAY", false)?,
        };

        let cfg = Self {
            model_path,
            tokenizer_path,
            model_name,
            host,
            port,
            max_tokens_cap: parse_env_usize("KYRO_MAX_TOKENS_CAP", 4096)?,
            max_prompt_bytes: parse_env_usize("KYRO_MAX_PROMPT_BYTES", 64 * 1024)?,
            max_messages: parse_env_usize("KYRO_MAX_MESSAGES", 256)?,
            request_timeout_secs: parse_env_u64("KYRO_REQUEST_TIMEOUT_SECS", 600)?,
            token_channel_capacity: parse_env_usize("KYRO_TOKEN_CHANNEL_CAPACITY", 256)?,
            total_memory_bytes: parse_env_u64("KYRO_TOTAL_MEMORY_BYTES", 4 * 1024 * 1024 * 1024)?,
            reserved_memory_bytes: parse_env_u64("KYRO_RESERVED_MEMORY_BYTES", 1024 * 1024 * 1024)?,
            kv_safety_watermark: parse_env_f64("KYRO_KV_SAFETY_WATERMARK", 0.9)?,
            otlp_endpoint,
            deployment_mode,
            allow_dummy_model: parse_env_bool("KYRO_ALLOW_DUMMY_MODEL", false)?,
            auth,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.model_name.trim().is_empty() {
            bail!("model name must not be empty");
        }
        if self.max_tokens_cap == 0 {
            bail!("max_tokens_cap must be greater than zero");
        }
        if self.max_prompt_bytes == 0 {
            bail!("max_prompt_bytes must be greater than zero");
        }
        if self.max_messages == 0 {
            bail!("max_messages must be greater than zero");
        }
        if self.request_timeout_secs == 0 {
            bail!("request_timeout_secs must be greater than zero");
        }
        if self.token_channel_capacity == 0 {
            bail!("token_channel_capacity must be greater than zero");
        }
        if self.total_memory_bytes == 0 {
            bail!("total_memory_bytes must be greater than zero");
        }
        if self.reserved_memory_bytes >= self.total_memory_bytes {
            bail!("reserved_memory_bytes must be smaller than total_memory_bytes");
        }
        if !(self.kv_safety_watermark > 0.0 && self.kv_safety_watermark <= 1.0) {
            bail!("kv_safety_watermark must be in (0, 1]");
        }
        if let Some(p) = &self.model_path {
            if !std::path::Path::new(p).exists() {
                bail!("model path does not exist: {}", p);
            }
        }
        if let Some(t) = &self.tokenizer_path {
            if !std::path::Path::new(t).exists() {
                bail!("tokenizer path does not exist: {}", t);
            }
        }

        for hash in &self.auth.api_key_hashes {
            if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                bail!(
                    "invalid API key hash {:?}; expected 64 hex characters of a SHA-256 digest",
                    hash
                );
            }
        }

        if self.deployment_mode == DeploymentMode::Production {
            if self.allow_dummy_model {
                bail!("KYRO_ALLOW_DUMMY_MODEL is not permitted in production mode");
            }
            if self.model_path.is_none() {
                bail!("production mode requires KYRO_MODEL_PATH with a real model");
            }
            if self.tokenizer_path.is_none() {
                bail!("production mode requires KYRO_TOKENIZER_PATH for real tokenization");
            }
            if !self.auth.enabled() && !self.auth.trust_gateway {
                bail!(
                    "production mode requires KYRO_API_KEY_HASHES or \
                     KYRO_TRUSTED_GATEWAY=true to define an authentication boundary"
                );
            }
        } else if !self.allow_dummy_model && self.tokenizer_path.is_none() {
            bail!(
                "a tokenizer is required unless KYRO_ALLOW_DUMMY_MODEL=true is set for development"
            );
        }

        Ok(())
    }
}

fn parse_env_f64(name: &str, default: f64) -> Result<f64> {
    match std::env::var(name) {
        Ok(v) => v
            .parse::<f64>()
            .map_err(|_| anyhow::anyhow!("invalid {} value: {:?}", name, v)),
        Err(_) => Ok(default),
    }
}

fn parse_env_u64(name: &str, default: u64) -> Result<u64> {
    match std::env::var(name) {
        Ok(v) => v
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("invalid {} value: {:?}", name, v)),
        Err(_) => Ok(default),
    }
}

fn parse_env_usize(name: &str, default: usize) -> Result<usize> {
    match std::env::var(name) {
        Ok(v) => v
            .parse::<usize>()
            .map_err(|_| anyhow::anyhow!("invalid {} value: {:?}", name, v)),
        Err(_) => Ok(default),
    }
}

fn parse_env_bool(name: &str, default: bool) -> Result<bool> {
    match std::env::var(name) {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(true),
            "0" | "false" | "no" | "off" => Ok(false),
            other => bail!(
                "invalid {} value: {:?}; expected true or false",
                name,
                other
            ),
        },
        Err(_) => Ok(default),
    }
}

fn parse_api_key_hashes() -> Result<Vec<String>> {
    let raw = match std::env::var("KYRO_API_KEY_HASHES") {
        Ok(v) => v,
        Err(_) => return Ok(Vec::new()),
    };
    let hashes: Vec<String> = raw
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .filter(|h| !h.is_empty())
        .collect();
    if hashes.is_empty() {
        bail!("KYRO_API_KEY_HASHES was set but contained no hashes");
    }
    Ok(hashes)
}

fn arg_value(flag: &str) -> Option<String> {
    let mut args = std::env::args();
    while let Some(arg) = args.next() {
        if arg == flag {
            return args.next();
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev_config() -> AppConfig {
        AppConfig {
            model_path: None,
            tokenizer_path: None,
            model_name: "kyro".into(),
            host: "127.0.0.1".into(),
            port: 3000,
            max_tokens_cap: 16,
            max_prompt_bytes: 1024,
            max_messages: 8,
            request_timeout_secs: 600,
            token_channel_capacity: 256,
            total_memory_bytes: 4 * 1024 * 1024 * 1024,
            reserved_memory_bytes: 1024 * 1024 * 1024,
            kv_safety_watermark: 0.9,
            otlp_endpoint: None,
            deployment_mode: DeploymentMode::Development,
            allow_dummy_model: true,
            auth: AuthConfig::default(),
        }
    }

    fn valid_hash() -> String {
        "a".repeat(64)
    }

    #[test]
    fn rejects_empty_model_name() {
        let mut cfg = dev_config();
        cfg.model_name = "  ".into();
        assert!(cfg.validate().is_err());
        cfg.model_name = "kyro".into();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn rejects_missing_model_path() {
        let mut cfg = dev_config();
        cfg.model_path = Some("/no/such/path".into());
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn development_requires_tokenizer_unless_dummy_allowed() {
        let mut cfg = dev_config();
        cfg.allow_dummy_model = false;
        assert!(cfg.validate().is_err());
        cfg.allow_dummy_model = true;
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn production_rejects_dummy_model() {
        let mut cfg = dev_config();
        cfg.deployment_mode = DeploymentMode::Production;
        cfg.auth.trust_gateway = true;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn production_requires_real_model_and_tokenizer() {
        let mut cfg = dev_config();
        cfg.deployment_mode = DeploymentMode::Production;
        cfg.allow_dummy_model = false;
        cfg.auth.trust_gateway = true;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn production_requires_auth_boundary() {
        let mut cfg = dev_config();
        cfg.deployment_mode = DeploymentMode::Production;
        cfg.allow_dummy_model = false;
        cfg.model_path = Some(".".into());
        cfg.tokenizer_path = Some(".".into());
        assert!(cfg.validate().is_err());
        cfg.auth.api_key_hashes = vec![valid_hash()];
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn rejects_invalid_memory_planner_config() {
        let mut cfg = dev_config();
        cfg.total_memory_bytes = 0;
        assert!(cfg.validate().is_err());
        cfg.total_memory_bytes = 4 * 1024 * 1024 * 1024;
        cfg.reserved_memory_bytes = cfg.total_memory_bytes;
        assert!(cfg.validate().is_err());
        cfg.reserved_memory_bytes = 1024 * 1024 * 1024;
        cfg.kv_safety_watermark = 0.0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_zero_token_channel_capacity() {
        let mut cfg = dev_config();
        cfg.token_channel_capacity = 0;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn rejects_malformed_api_key_hash() {
        let mut cfg = dev_config();
        cfg.auth.api_key_hashes = vec!["not-a-hash".into()];
        assert!(cfg.validate().is_err());
    }
}
