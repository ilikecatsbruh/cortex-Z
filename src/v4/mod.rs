//! Cortex Z V4: CUDA-first dense Transformer foundation.
//! V3 remains available as the historical CPU/native baseline.

#[cfg(feature = "cuda")]
pub mod cuda;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub max_seq_len: usize,
    pub tie_embeddings: bool,
}

impl ModelConfig {
    /// A GQA/SwiGLU decoder configuration close to 150B parameters.
    pub fn reference_150b() -> Self {
        Self {
            vocab_size: 131_072,
            hidden_size: 12_288,
            intermediate_size: 32_768,
            num_layers: 96,
            num_heads: 96,
            num_kv_heads: 8,
            max_seq_len: 8_192,
            tie_embeddings: true,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size < 2 || self.hidden_size == 0 || self.intermediate_size == 0
            || self.num_layers == 0 || self.num_heads == 0 || self.num_kv_heads == 0
            || self.max_seq_len == 0
        {
            return Err("all model dimensions must be non-zero and vocabulary must contain at least two tokens".into());
        }
        if self.hidden_size % self.num_heads != 0 {
            return Err("hidden_size must be divisible by num_heads".into());
        }
        if self.num_heads % self.num_kv_heads != 0 {
            return Err("num_heads must be divisible by num_kv_heads for grouped-query attention".into());
        }
        Ok(())
    }

    /// Counts embedding, attention, SwiGLU, and RMSNorm parameters.
    /// Uses checked arithmetic so invalid giant configurations cannot silently overflow.
    pub fn parameter_count(&self) -> Result<u64, String> {
        self.validate()?;
        let h = self.hidden_size as u64;
        let f = self.intermediate_size as u64;
        let vocab = self.vocab_size as u64;
        let layers = self.num_layers as u64;
        let head_dim = h / self.num_heads as u64;
        let kv_dim = head_dim.checked_mul(self.num_kv_heads as u64)
            .ok_or("KV dimension overflow")?;

        let attention = 2_u64.checked_mul(h.checked_mul(h).ok_or("attention parameter overflow")?)
            .and_then(|v| v.checked_add(2 * h * kv_dim))
            .ok_or("attention parameter overflow")?;
        let swiglu = 3_u64.checked_mul(h.checked_mul(f).ok_or("SwiGLU parameter overflow")?)
            .ok_or("SwiGLU parameter overflow")?;
        let norms = 2 * h;
        let per_layer = attention.checked_add(swiglu).and_then(|v| v.checked_add(norms))
            .ok_or("layer parameter overflow")?;
        let transformer = per_layer.checked_mul(layers).ok_or("model parameter overflow")?;
        let embeddings = vocab.checked_mul(h).ok_or("embedding parameter overflow")?;
        let output = if self.tie_embeddings { 0 } else { embeddings };
        transformer.checked_add(embeddings).and_then(|v| v.checked_add(output))
            .and_then(|v| v.checked_add(h))
            .ok_or_else(|| "total parameter count overflow".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_configuration_is_near_150b() {
        let config = ModelConfig::reference_150b();
        let params = config.parameter_count().unwrap();
        assert_eq!(params, 148_984_049_664);
    }

    #[test]
    fn rejects_invalid_gqa_dimensions() {
        let mut config = ModelConfig::reference_150b();
        config.num_kv_heads = 7;
        assert!(config.validate().is_err());
    }

    #[test]
    fn rejects_non_divisible_hidden_size() {
        let mut config = ModelConfig::reference_150b();
        config.hidden_size += 1;
        assert!(config.validate().is_err());
    }
}
