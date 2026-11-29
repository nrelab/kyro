use crate::model::config::LlamaConfig;

/// Estimates KV-cache capacity from model geometry and device memory.
#[derive(Debug, Clone)]
pub struct MemoryPlanner {
    pub num_layers: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub block_size_tokens: usize,
    pub kv_dtype_bytes: usize,
    pub total_memory_bytes: u64,
    pub reserved_bytes: u64,
    pub safety_watermark: f64,
}

impl MemoryPlanner {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_layers: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size_tokens: usize,
        kv_dtype_bytes: usize,
        total_memory_bytes: u64,
        reserved_bytes: u64,
        safety_watermark: f64,
    ) -> Self {
        Self {
            num_layers: num_layers.max(1),
            num_kv_heads: num_kv_heads.max(1),
            head_dim: head_dim.max(1),
            block_size_tokens: block_size_tokens.max(1),
            kv_dtype_bytes: kv_dtype_bytes.max(1),
            total_memory_bytes,
            reserved_bytes: reserved_bytes.min(total_memory_bytes),
            safety_watermark: safety_watermark.clamp(0.0, 1.0),
        }
    }

    pub fn from_llama_config(
        config: &LlamaConfig,
        block_size_tokens: usize,
        kv_dtype_bytes: usize,
        total_memory_bytes: u64,
        reserved_bytes: u64,
        safety_watermark: f64,
    ) -> Self {
        Self::new(
            config.num_hidden_layers,
            config.num_key_value_heads,
            config.hidden_size / config.num_attention_heads,
            block_size_tokens,
            kv_dtype_bytes,
            total_memory_bytes,
            reserved_bytes,
            safety_watermark,
        )
    }

    /// Bytes required to store one token's key and value across all layers.
    pub fn bytes_per_token(&self) -> usize {
        2 * self.num_layers * self.num_kv_heads * self.head_dim * self.kv_dtype_bytes
    }

    /// Bytes required for one block of `block_size_tokens` tokens.
    pub fn bytes_per_block(&self) -> usize {
        self.bytes_per_token() * self.block_size_tokens
    }

    /// Maximum GPU blocks that fit within the watermarked, reserved budget.
    pub fn max_gpu_blocks(&self) -> usize {
        if self.bytes_per_block() == 0 {
            return 0;
        }
        let usable = self.total_memory_bytes.saturating_sub(self.reserved_bytes);
        let watermarked = (usable as f64 * self.safety_watermark).floor() as u64;
        (watermarked / self.bytes_per_block() as u64) as usize
    }

    pub fn estimated_capacity_bytes(&self) -> u64 {
        self.max_gpu_blocks() as u64 * self.bytes_per_block() as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derives_block_capacity_from_geometry() {
        let planner = MemoryPlanner::new(2, 4, 8, 4, 2, 4096, 256, 0.9);
        assert_eq!(planner.bytes_per_token(), 2 * 2 * 4 * 8 * 2);
        assert_eq!(planner.bytes_per_block(), planner.bytes_per_token() * 4);
        assert!(planner.max_gpu_blocks() > 0);
        assert!(planner.estimated_capacity_bytes() <= 4096);
    }

    #[test]
    fn zero_or_invalid_geometry_does_not_panic() {
        let planner = MemoryPlanner::new(0, 0, 0, 0, 0, 64, 1000, 2.0);
        assert_eq!(planner.bytes_per_block(), 2);
        assert_eq!(planner.max_gpu_blocks(), 0);
    }
}
