//! Native next-token training baseline for Cortex Z V3.
//! This is a compact context-averaged embedding language model, not the planned Transformer.
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use super::corpus::TokenStream;
use super::tokenizer::{ByteTokenizer, BOS_ID, EOS_ID, VOCAB_SIZE};

const MAGIC: &[u8; 8] = b"CZLM0001";

#[derive(Clone)]
pub struct TrainConfig {
    pub embedding_dim: usize,
    pub context_len: usize,
    pub epochs: usize,
    pub learning_rate: f32,
    pub max_steps: u64,
    pub seed: u64,
}
impl Default for TrainConfig {
    fn default() -> Self {
        Self { embedding_dim: 64, context_len: 32, epochs: 1, learning_rate: 0.003, max_steps: 0, seed: 42 }
    }
}
#[derive(Debug, Default)]
pub struct TrainStats { pub steps: u64, pub mean_loss: f64, pub tokens_seen: u64 }

struct AdamSlot { m: Vec<f32>, v: Vec<f32> }
pub struct TinyLanguageModel {
    dim: usize,
    context: usize,
    embeddings: Vec<f32>,
    output: Vec<f32>,
    emb_opt: AdamSlot,
    out_opt: AdamSlot,
    step: u64,
}
impl TinyLanguageModel {
    pub fn new(dim: usize, context: usize, seed: u64) -> Result<Self, String> {
        if dim == 0 || context == 0 || dim > 4096 || context > 4096 {
            return Err("embedding dimension and context length must be between 1 and 4096".into());
        }
        let mut rng = Rng::new(seed);
        let mut embeddings = vec![0.0; VOCAB_SIZE * dim];
        let mut output = vec![0.0; VOCAB_SIZE * dim];
        let scale = (1.0 / dim as f32).sqrt();
        for x in &mut embeddings { *x = rng.range(-scale, scale); }
        for x in &mut output { *x = rng.range(-scale, scale); }
        Ok(Self {
            dim, context, embeddings,
            output,
            emb_opt: AdamSlot { m: vec![0.0; VOCAB_SIZE * dim], v: vec![0.0; VOCAB_SIZE * dim] },
            out_opt: AdamSlot { m: vec![0.0; VOCAB_SIZE * dim], v: vec![0.0; VOCAB_SIZE * dim] },
            step: 0,
        })
    }

    fn train_one(&mut self, context_ids: &[u16], target: u16, lr: f32) -> Result<f32, String> {
        if context_ids.is_empty() || context_ids.len() > self.context {
            return Err("training context is empty or exceeds configured context length".into());
        }
        if usize::from(target) >= VOCAB_SIZE || context_ids.iter().any(|&t| usize::from(t) >= VOCAB_SIZE) {
            return Err("corpus contains a token outside the model vocabulary".into());
        }
        let count = context_ids.len() as f32;
        let mut hidden = vec![0.0; self.dim];
        for &id in context_ids {
            let base = usize::from(id) * self.dim;
            for d in 0..self.dim { hidden[d] += self.embeddings[base + d] / count; }
        }
        let mut logits = vec![0.0; VOCAB_SIZE];
        let mut max_logit = f32::NEG_INFINITY;
        for token in 0..VOCAB_SIZE {
            let base = token * self.dim;
            let mut sum = 0.0;
            for d in 0..self.dim { sum += self.output[base + d] * hidden[d]; }
            logits[token] = sum;
            max_logit = max_logit.max(sum);
        }
        let mut total = 0.0;
        for x in &mut logits { *x = (*x - max_logit).exp(); total += *x; }
        if !total.is_finite() || total <= 0.0 { return Err("non-finite softmax during training".into()); }
        for x in &mut logits { *x /= total; }
        let target_index = usize::from(target);
        let loss = -logits[target_index].max(1e-12).ln();

        let mut grad_hidden = vec![0.0; self.dim];
        let mut grad_output = vec![0.0; self.output.len()];
        for token in 0..VOCAB_SIZE {
            let error = logits[token] - if token == target_index { 1.0 } else { 0.0 };
            let base = token * self.dim;
            for d in 0..self.dim {
                grad_output[base + d] = error * hidden[d];
                grad_hidden[d] += error * self.output[base + d];
            }
        }
        let mut grad_embeddings = vec![0.0; self.embeddings.len()];
        for &id in context_ids {
            let base = usize::from(id) * self.dim;
            for d in 0..self.dim { grad_embeddings[base + d] += grad_hidden[d] / count; }
        }
        self.step += 1;
        adamw(&mut self.output, &grad_output, &mut self.out_opt, self.step, lr);
        adamw(&mut self.embeddings, &grad_embeddings, &mut self.emb_opt, self.step, lr);
        Ok(loss)
    }

    pub fn train_corpus<P: AsRef<Path>>(&mut self, path: P, config: &TrainConfig) -> Result<TrainStats, String> {
        let mut stats = TrainStats::default();
        let mut loss_sum = 0.0_f64;
        for epoch in 0..config.epochs {
            let mut stream = TokenStream::open(path.as_ref())?;
            loop {
                let chunk = stream.read_sequence(4096)?;
                if chunk.is_empty() { break; }
                stats.tokens_seen += chunk.len() as u64;
                for i in 1..chunk.len() {
                    let target = chunk[i];
                    if target == BOS_ID { continue; }
                    let start = i.saturating_sub(self.context);
                    let context = &chunk[start..i];
                    let loss = self.train_one(context, target, config.learning_rate)?;
                    if !loss.is_finite() { return Err("training produced non-finite loss".into()); }
                    loss_sum += f64::from(loss);
                    stats.steps += 1;
                    if config.max_steps > 0 && stats.steps >= config.max_steps { break; }
                }
                if config.max_steps > 0 && stats.steps >= config.max_steps { break; }
            }
            eprintln!("epoch {} complete | steps {} | mean loss {:.5}", epoch + 1, stats.steps,
                if stats.steps == 0 { 0.0 } else { loss_sum / stats.steps as f64 });
            if config.max_steps > 0 && stats.steps >= config.max_steps { break; }
        }
        stats.mean_loss = if stats.steps == 0 { 0.0 } else { loss_sum / stats.steps as f64 };
        if stats.steps == 0 { return Err("corpus contained no trainable next-token examples".into()); }
        Ok(stats)
    }

    pub fn save<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let file = File::create(path.as_ref()).map_err(io_error)?;
        let mut w = BufWriter::new(file);
        w.write_all(MAGIC).map_err(io_error)?;
        w.write_all(&(VOCAB_SIZE as u32).to_le_bytes()).map_err(io_error)?;
        w.write_all(&(self.dim as u32).to_le_bytes()).map_err(io_error)?;
        w.write_all(&(self.context as u32).to_le_bytes()).map_err(io_error)?;
        for x in self.embeddings.iter().chain(self.output.iter()) {
            w.write_all(&x.to_le_bytes()).map_err(io_error)?;
        }
        w.flush().map_err(io_error)
    }

    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let mut r = File::open(path.as_ref()).map_err(io_error)?;
        let mut header = [0_u8; 20];
        r.read_exact(&mut header).map_err(io_error)?;
        if &header[..8] != MAGIC { return Err("not a Cortex CZLM checkpoint".into()); }
        let vocab = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
        let context = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
        if vocab != VOCAB_SIZE || dim == 0 || dim > 4096 || context == 0 || context > 4096 {
            return Err("invalid checkpoint dimensions".into());
        }
        let count = vocab.checked_mul(dim).ok_or("checkpoint dimensions overflow")?;
        let mut values = vec![0.0_f32; count * 2];
        for x in &mut values {
            let mut b = [0_u8; 4];
            r.read_exact(&mut b).map_err(io_error)?;
            *x = f32::from_le_bytes(b);
            if !x.is_finite() { return Err("checkpoint contains non-finite weights".into()); }
        }
        let mut extra = [0_u8; 1];
        if r.read(&mut extra).map_err(io_error)? != 0 { return Err("checkpoint has unexpected trailing data".into()); }
        Ok(Self {
            dim, context,
            embeddings: values[..count].to_vec(),
            output: values[count..].to_vec(),
            emb_opt: AdamSlot { m: vec![0.0; count], v: vec![0.0; count] },
            out_opt: AdamSlot { m: vec![0.0; count], v: vec![0.0; count] },
            step: 0,
        })
    }

    pub fn generate(&self, prompt: &str, new_tokens: usize) -> Result<String, String> {
        let tokenizer = ByteTokenizer;
        let mut tokens = tokenizer.encode(prompt, false);
        if tokens.is_empty() { tokens.push(BOS_ID); }
        for _ in 0..new_tokens {
            let start = tokens.len().saturating_sub(self.context);
            let ctx = &tokens[start..];
            let mut hidden = vec![0.0; self.dim];
            for &id in ctx {
                let base = usize::from(id) * self.dim;
                for d in 0..self.dim { hidden[d] += self.embeddings[base + d] / ctx.len() as f32; }
            }
            let mut best = 0usize;
            let mut best_score = f32::NEG_INFINITY;
            for token in 0..VOCAB_SIZE {
                let base = token * self.dim;
                let score = (0..self.dim).map(|d| self.output[base + d] * hidden[d]).sum::<f32>();
                if score > best_score { best_score = score; best = token; }
            }
            if best == usize::from(EOS_ID) { break; }
            tokens.push(best as u16);
        }
        tokenizer.decode(&tokens)
    }
}
fn adamw(weights: &mut [f32], grad: &[f32], slot: &mut AdamSlot, step: u64, lr: f32) {
    let b1 = 0.9_f32;
    let b2 = 0.999_f32;
    let correction1 = 1.0 - b1.powf(step as f32);
    let correction2 = 1.0 - b2.powf(step as f32);
    for i in 0..weights.len() {
        let g = grad[i].clamp(-5.0, 5.0);
        slot.m[i] = b1 * slot.m[i] + (1.0 - b1) * g;
        slot.v[i] = b2 * slot.v[i] + (1.0 - b2) * g * g;
        let m = slot.m[i] / correction1;
        let v = slot.v[i] / correction2;
        weights[i] -= lr * (m / (v.sqrt() + 1e-8) + 0.01 * weights[i]);
    }
}
fn io_error(e: std::io::Error) -> String { e.to_string() }
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed }) }
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }
    fn range(&mut self, lo: f32, hi: f32) -> f32 { lo + (hi - lo) * (self.next() as f32 / u32::MAX as f32) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn trains_and_round_trips_checkpoint() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("cortex-z-test-{}.czlm", std::process::id()));
        let mut model = TinyLanguageModel::new(8, 4, 7).unwrap();
        let before = model.train_one(&[BOS_ID, 65, 66], 67, 0.001).unwrap();
        assert!(before.is_finite());
        model.save(&path).unwrap();
        let loaded = TinyLanguageModel::load(&path).unwrap();
        assert_eq!(loaded.dim, 8);
        assert_eq!(loaded.context, 4);
        fs::remove_file(path).unwrap();
    }
    #[test]
    fn invalid_config_is_rejected() { assert!(TinyLanguageModel::new(0, 8, 1).is_err()); }
}
