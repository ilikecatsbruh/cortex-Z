//! Experimental decoder-only Transformer building block for Cortex Z V2.
//!
//! CPU reference implementation: causal multi-head self-attention, RoPE,
//! RMSNorm, residual connections, and a SwiGLU feed-forward network.
//! This is an architecture foundation, not a trained language model.

#[derive(Clone, Debug)]
pub struct TransformerConfig {
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub rope_theta: f32,
    pub rms_epsilon: f32,
}

impl TransformerConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0 || self.num_heads == 0 || self.intermediate_size == 0 {
            return Err("Transformer dimensions must be non-zero".into());
        }
        if self.hidden_size % self.num_heads != 0 {
            return Err("hidden_size must be divisible by num_heads".into());
        }
        if (self.hidden_size / self.num_heads) % 2 != 0 {
            return Err("RoPE requires an even attention head dimension".into());
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err("RoPE theta must be finite and positive".into());
        }
        if !self.rms_epsilon.is_finite() || self.rms_epsilon <= 0.0 {
            return Err("RMSNorm epsilon must be finite and positive".into());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Linear {
    // Output-major: weight[out][input].
    weight: Vec<Vec<f32>>,
    bias: Vec<f32>,
}

impl Linear {
    fn new(input: usize, output: usize, rng: &mut Rng) -> Self {
        let scale = (2.0 / (input + output) as f32).sqrt();
        Self {
            weight: (0..output).map(|_| (0..input).map(|_| rng.range(-scale, scale)).collect()).collect(),
            bias: vec![0.0; output],
        }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        self.weight.iter().zip(&self.bias)
            .map(|(row, b)| row.iter().zip(x).map(|(w, v)| w * v).sum::<f32>() + b)
            .collect()
    }
}

#[derive(Clone, Debug)]
struct RmsNorm {
    scale: Vec<f32>,
    epsilon: f32,
}

impl RmsNorm {
    fn new(width: usize, epsilon: f32) -> Self {
        Self { scale: vec![1.0; width], epsilon }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mean_square = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
        let inv_rms = (mean_square + self.epsilon).sqrt().recip();
        x.iter().zip(&self.scale).map(|(v, s)| v * inv_rms * s).collect()
    }
}

#[derive(Clone, Debug)]
pub struct TransformerBlock {
    config: TransformerConfig,
    attention_norm: RmsNorm,
    ffn_norm: RmsNorm,
    query: Linear,
    key: Linear,
    value: Linear,
    attention_output: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl TransformerBlock {
    pub fn new(config: TransformerConfig, seed: u64) -> Result<Self, String> {
        config.validate()?;
        let width = config.hidden_size;
        let mut rng = Rng::new(seed);
        Ok(Self {
            attention_norm: RmsNorm::new(width, config.rms_epsilon),
            ffn_norm: RmsNorm::new(width, config.rms_epsilon),
            query: Linear::new(width, width, &mut rng),
            key: Linear::new(width, width, &mut rng),
            value: Linear::new(width, width, &mut rng),
            attention_output: Linear::new(width, width, &mut rng),
            gate: Linear::new(width, config.intermediate_size, &mut rng),
            up: Linear::new(width, config.intermediate_size, &mut rng),
            down: Linear::new(config.intermediate_size, width, &mut rng),
            config,
        })
    }

    /// Forward a sequence of hidden states with a causal attention mask.
    /// Input and output shape: [sequence_length][hidden_size].
    pub fn forward(&self, sequence: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, String> {
        if sequence.is_empty() {
            return Err("Transformer input sequence cannot be empty".into());
        }
        if sequence.iter().any(|token| token.len() != self.config.hidden_size) {
            return Err(format!("each token must contain {} hidden values", self.config.hidden_size));
        }

        let normalized: Vec<Vec<f32>> = sequence.iter()
            .map(|token| self.attention_norm.forward(token)).collect();
        let mut queries: Vec<Vec<f32>> = normalized.iter().map(|x| self.query.forward(x)).collect();
        let mut keys: Vec<Vec<f32>> = normalized.iter().map(|x| self.key.forward(x)).collect();
        let values: Vec<Vec<f32>> = normalized.iter().map(|x| self.value.forward(x)).collect();

        let head_dim = self.config.hidden_size / self.config.num_heads;
        for position in 0..sequence.len() {
            apply_rope(&mut queries[position], position, self.config.num_heads, self.config.rope_theta);
            apply_rope(&mut keys[position], position, self.config.num_heads, self.config.rope_theta);
        }

        let mut attended = vec![vec![0.0; self.config.hidden_size]; sequence.len()];
        let scale = (head_dim as f32).sqrt().recip();
        for position in 0..sequence.len() {
            for head in 0..self.config.num_heads {
                let start = head * head_dim;
                let end = start + head_dim;
                let mut scores = Vec::with_capacity(position + 1);
                for prior in 0..=position {
                    let score = queries[position][start..end].iter()
                        .zip(&keys[prior][start..end])
                        .map(|(q, k)| q * k).sum::<f32>() * scale;
                    scores.push(score);
                }
                softmax_in_place(&mut scores);
                for (prior, probability) in scores.iter().enumerate() {
                    for dim in 0..head_dim {
                        attended[position][start + dim] += probability * values[prior][start + dim];
                    }
                }
            }
        }

        let mut output = Vec::with_capacity(sequence.len());
        for position in 0..sequence.len() {
            let projected = self.attention_output.forward(&attended[position]);
            let residual: Vec<f32> = sequence[position].iter().zip(projected)
                .map(|(a, b)| a + b).collect();

            let normalized_ffn = self.ffn_norm.forward(&residual);
            let gate = self.gate.forward(&normalized_ffn);
            let up = self.up.forward(&normalized_ffn);
            let activated: Vec<f32> = gate.iter().zip(up)
                .map(|(g, u)| silu(*g) * u).collect();
            let down = self.down.forward(&activated);
            output.push(residual.iter().zip(down).map(|(a, b)| a + b).collect());
        }
        Ok(output)
    }
}

fn apply_rope(vector: &mut [f32], position: usize, heads: usize, theta: f32) {
    let head_dim = vector.len() / heads;
    for head in 0..heads {
        let base = head * head_dim;
        for pair in 0..(head_dim / 2) {
            let exponent = (2 * pair) as f32 / head_dim as f32;
            let angle = position as f32 / theta.powf(exponent);
            let (sin, cos) = angle.sin_cos();
            let i = base + pair * 2;
            let x = vector[i];
            let y = vector[i + 1];
            vector[i] = x * cos - y * sin;
            vector[i + 1] = x * sin + y * cos;
        }
    }
}

fn softmax_in_place(values: &mut [f32]) {
    let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for value in values.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let denominator = sum.max(f32::MIN_POSITIVE);
    for value in values {
        *value /= denominator;
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }

    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    fn range(&mut self, min: f32, max: f32) -> f32 {
        min + (max - min) * (self.next() as f32 / u32::MAX as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TransformerConfig {
        TransformerConfig {
            hidden_size: 16,
            num_heads: 4,
            intermediate_size: 32,
            rope_theta: 10_000.0,
            rms_epsilon: 1e-5,
        }
    }

    #[test]
    fn causal_transformer_returns_finite_sequence() {
        let block = TransformerBlock::new(config(), 42).unwrap();
        let input = vec![vec![0.1; 16], vec![0.2; 16], vec![-0.1; 16]];
        let output = block.forward(&input).unwrap();
        assert_eq!(output.len(), 3);
        assert!(output.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_invalid_dimensions_and_shapes() {
        let mut invalid = config();
        invalid.hidden_size = 15;
        assert!(TransformerBlock::new(invalid, 1).is_err());

        let block = TransformerBlock::new(config(), 1).unwrap();
        assert!(block.forward(&[vec![0.0; 8]]).is_err());
        assert!(block.forward(&[]).is_err());
    }

    #[test]
    fn causal_attention_does_not_read_future_tokens() {
        let block = TransformerBlock::new(config(), 99).unwrap();
        let prefix = vec![vec![0.1; 16], vec![0.2; 16]];
        let extended = vec![prefix[0].clone(), prefix[1].clone(), vec![50.0; 16]];
        let a = block.forward(&prefix).unwrap();
        let b = block.forward(&extended).unwrap();
        for i in 0..2 {
            for j in 0..16 {
                assert!((a[i][j] - b[i][j]).abs() < 1e-5);
            }
        }
    }
}
