use crate::layer::{silu_derivative, DenseLayer};

/// Tiny deterministic PRNG so the core has no external dependencies.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed } }
    }

    fn next_u32(&mut self) -> u32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        (self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    pub fn range(&mut self, min: f32, max: f32) -> f32 {
        let unit = self.next_u32() as f32 / u32::MAX as f32;
        min + (max - min) * unit
    }
}

#[derive(Clone, Debug)]
struct LayerMoments {
    weight_m: Vec<Vec<f32>>,
    weight_v: Vec<Vec<f32>>,
    bias_m: Vec<f32>,
    bias_v: Vec<f32>,
    value_weight_m: Option<Vec<Vec<f32>>>,
    value_weight_v: Option<Vec<Vec<f32>>>,
    value_bias_m: Option<Vec<f32>>,
    value_bias_v: Option<Vec<f32>>,
}

impl LayerMoments {
    fn zeroed(layer: &DenseLayer) -> Self {
        let zeros_like = |matrix: &[Vec<f32>]| matrix.iter().map(|row| vec![0.0; row.len()]).collect();
        Self {
            weight_m: zeros_like(&layer.weights),
            weight_v: zeros_like(&layer.weights),
            bias_m: vec![0.0; layer.biases.len()],
            bias_v: vec![0.0; layer.biases.len()],
            value_weight_m: layer.value_weights.as_ref().map(|m| zeros_like(m)),
            value_weight_v: layer.value_weights.as_ref().map(|m| zeros_like(m)),
            value_bias_m: layer.value_biases.as_ref().map(|v| vec![0.0; v.len()]),
            value_bias_v: layer.value_biases.as_ref().map(|v| vec![0.0; v.len()]),
        }
    }
}

#[derive(Clone, Debug)]
struct AdamWState {
    step: u64,
    moments: Vec<LayerMoments>,
}

impl AdamWState {
    fn new(layers: &[DenseLayer]) -> Self {
        Self { step: 0, moments: layers.iter().map(LayerMoments::zeroed).collect() }
    }
}

#[derive(Clone, Debug)]
pub struct Network {
    pub layers: Vec<DenseLayer>,
    input_size: usize,
    output_size: usize,
    adamw: AdamWState,
}

impl Network {
    pub fn new(sizes: &[usize], seed: u64) -> Result<Self, String> {
        Self::new_with_linear_output(sizes, seed, false)
    }

    /// Hidden layers use SwiGLU; the output is sigmoid or unrestricted linear.
    pub fn new_with_linear_output(sizes: &[usize], seed: u64, linear_output: bool) -> Result<Self, String> {
        if sizes.len() < 2 || sizes.iter().any(|&n| n == 0) {
            return Err("network needs at least two non-zero layer sizes".into());
        }

        let mut rng = Rng::new(seed);
        let mut layers = Vec::with_capacity(sizes.len() - 1);
        let last = sizes.len() - 2;
        for (index, pair) in sizes.windows(2).enumerate() {
            if index == last {
                layers.push(DenseLayer::new(pair[0], pair[1], &mut rng, linear_output));
            } else {
                layers.push(DenseLayer::new_swiglu(pair[0], pair[1], &mut rng));
            }
        }

        let adamw = AdamWState::new(&layers);
        Ok(Self { layers, input_size: sizes[0], output_size: *sizes.last().unwrap(), adamw })
    }

    /// Widen every hidden layer while preserving its initial function.
    pub fn expand_hidden(&mut self, factor: usize) -> Result<(), String> {
        if factor < 2 { return Err("expansion factor must be at least 2".into()); }
        if self.layers.len() < 2 { return Err("network needs a hidden layer to expand".into()); }

        let last = self.layers.len() - 1;
        let mut expanded = Vec::with_capacity(self.layers.len());

        for (index, old) in self.layers.iter().enumerate() {
            let input_repeat = if index == 0 { 1 } else { factor };
            let output_repeat = if index == last { 1 } else { factor };
            let weights = expand_matrix(&old.weights, input_repeat, output_repeat);
            let biases = repeat_values(&old.biases, output_repeat);
            let value_weights = old.value_weights.as_ref()
                .map(|matrix| expand_matrix(matrix, input_repeat, output_repeat));
            let value_biases = old.value_biases.as_ref()
                .map(|values| repeat_values(values, output_repeat));
            expanded.push(DenseLayer { weights, biases, value_weights, value_biases, linear: old.linear });
        }

        self.layers = expanded;
        self.output_size = self.layers[last].biases.len();
        // A changed topology invalidates old AdamW moments.
        self.adamw = AdamWState::new(&self.layers);
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        self.layers.iter().map(|layer| {
            let primary = layer.biases.len() + layer.weights.iter().map(Vec::len).sum::<usize>();
            let gated = layer.value_biases.as_ref().map_or(0, Vec::len)
                + layer.value_weights.as_ref().map_or(0, |m| m.iter().map(Vec::len).sum::<usize>());
            primary + gated
        }).sum()
    }

    pub fn layer_sizes(&self) -> Vec<usize> {
        let mut sizes = vec![self.input_size];
        sizes.extend(self.layers.iter().map(|layer| layer.biases.len()));
        sizes
    }

    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if input.len() != self.input_size {
            return Err(format!("network expects {} inputs, got {}", self.input_size, input.len()));
        }
        let mut values = input.to_vec();
        for layer in &self.layers { values = layer.forward(&values); }
        Ok(values)
    }

    pub fn train(&mut self, input: &[f32], target: &[f32], learning_rate: f32) -> Result<f32, String> {
        if input.len() != self.input_size {
            return Err(format!("network expects {} inputs, got {}", self.input_size, input.len()));
        }
        if target.len() != self.output_size {
            return Err(format!("network expects {} targets, got {}", self.output_size, target.len()));
        }
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err("learning rate must be finite and positive".into());
        }
        if target.iter().any(|value| !value.is_finite()) || input.iter().any(|value| !value.is_finite()) {
            return Err("training sample contains a non-finite value".into());
        }

        let mut activations = vec![input.to_vec()];
        let mut caches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (next, cache) = layer.forward_cached(activations.last().unwrap());
            activations.push(next);
            caches.push(cache);
        }

        let prediction = activations.last().unwrap();
        let loss = prediction.iter().zip(target.iter())
            .map(|(y, t)| (y - t).powi(2)).sum::<f32>() / target.len() as f32;

        // Each layer delta is expressed in the output neuron's preactivation space.
        let mut deltas: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let last = self.layers.len() - 1;
        deltas[last] = prediction.iter().zip(target.iter()).map(|(&y, &t)| {
            let derivative = if self.layers[last].linear { 1.0 } else { y * (1.0 - y) };
            (y - t) * derivative * (2.0 / target.len() as f32)
        }).collect();

        // Backpropagate hidden SwiGLU blocks from the output layer toward the input.
        // Store separate gate/value deltas for each hidden layer.
        let mut gate_deltas: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let mut value_deltas: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        for layer_index in (0..last).rev() {
            let (gate_pre, value_pre) = caches[layer_index].as_ref().unwrap();
            let upstream = if layer_index == last - 1 {
                let next = &self.layers[last];
                let mut result = vec![0.0; gate_pre.len()];
                for neuron in 0..gate_pre.len() {
                    result[neuron] = next.weights.iter().zip(deltas[last].iter())
                        .map(|(row, &d)| row[neuron] * d).sum();
                }
                result
            } else {
                let next = &self.layers[layer_index + 1];
                let next_gate = &gate_deltas[layer_index + 1];
                let next_value = &value_deltas[layer_index + 1];
                (0..gate_pre.len()).map(|neuron| {
                    next.weights.iter().enumerate().map(|(out, row)| {
                        row[neuron] * next_gate[out]
                            + next.value_weights.as_ref().unwrap()[out][neuron] * next_value[out]
                    }).sum::<f32>()
                }).collect()
            };

            let mut gd = vec![0.0; gate_pre.len()];
            let mut vd = vec![0.0; gate_pre.len()];
            for neuron in 0..gate_pre.len() {
                let gate = crate::layer::silu(gate_pre[neuron]);
                let value = value_pre[neuron];
                gd[neuron] = upstream[neuron] * value * silu_derivative(gate_pre[neuron]);
                vd[neuron] = upstream[neuron] * gate;
            }
            gate_deltas[layer_index] = gd;
            value_deltas[layer_index] = vd;
        }

        self.adamw.step = self.adamw.step.saturating_add(1);
        let step = self.adamw.step;
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPSILON: f32 = 1.0e-8;
        const WEIGHT_DECAY: f32 = 0.01;
        let correction1 = 1.0 - BETA1.powf(step as f32);
        let correction2 = 1.0 - BETA2.powf(step as f32);

        for layer_index in 0..self.layers.len() {
            let previous = &activations[layer_index];
            let layer = &mut self.layers[layer_index];
            let moments = &mut self.adamw.moments[layer_index];

            for neuron in 0..layer.weights.len() {
                for input_index in 0..previous.len() {
                    let gradient = if layer.is_swiglu() {
                        gate_deltas[layer_index][neuron] * previous[input_index]
                    } else {
                        deltas[layer_index][neuron] * previous[input_index]
                    };
                    adamw_update(
                        &mut layer.weights[neuron][input_index],
                        &mut moments.weight_m[neuron][input_index],
                        &mut moments.weight_v[neuron][input_index],
                        gradient, learning_rate, correction1, correction2,
                        BETA1, BETA2, EPSILON, WEIGHT_DECAY, true,
                    );
                }
                let gradient = if layer.is_swiglu() {
                    gate_deltas[layer_index][neuron]
                } else {
                    deltas[layer_index][neuron]
                };
                adamw_update(
                    &mut layer.biases[neuron],
                    &mut moments.bias_m[neuron],
                    &mut moments.bias_v[neuron],
                    gradient, learning_rate, correction1, correction2,
                    BETA1, BETA2, EPSILON, WEIGHT_DECAY, false,
                );
            }

            if let (Some(weights), Some(biases), Some(weight_m), Some(weight_v), Some(bias_m), Some(bias_v)) = (
                layer.value_weights.as_mut(), layer.value_biases.as_mut(),
                moments.value_weight_m.as_mut(), moments.value_weight_v.as_mut(),
                moments.value_bias_m.as_mut(), moments.value_bias_v.as_mut(),
            ) {
                for neuron in 0..weights.len() {
                    for input_index in 0..previous.len() {
                        let gradient = value_deltas[layer_index][neuron] * previous[input_index];
                        adamw_update(
                            &mut weights[neuron][input_index],
                            &mut weight_m[neuron][input_index],
                            &mut weight_v[neuron][input_index],
                            gradient, learning_rate, correction1, correction2,
                            BETA1, BETA2, EPSILON, WEIGHT_DECAY, true,
                        );
                    }
                    adamw_update(
                        &mut biases[neuron], &mut bias_m[neuron], &mut bias_v[neuron],
                        value_deltas[layer_index][neuron], learning_rate, correction1, correction2,
                        BETA1, BETA2, EPSILON, WEIGHT_DECAY, false,
                    );
                }
            }
        }

        Ok(loss)
    }
}

#[allow(clippy::too_many_arguments)]
fn adamw_update(
    parameter: &mut f32,
    first_moment: &mut f32,
    second_moment: &mut f32,
    gradient: f32,
    learning_rate: f32,
    correction1: f32,
    correction2: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    decay: bool,
) {
    *first_moment = beta1 * *first_moment + (1.0 - beta1) * gradient;
    *second_moment = beta2 * *second_moment + (1.0 - beta2) * gradient * gradient;
    let m_hat = *first_moment / correction1.max(f32::MIN_POSITIVE);
    let v_hat = *second_moment / correction2.max(f32::MIN_POSITIVE);
    if decay {
        *parameter *= 1.0 - learning_rate * weight_decay;
    }
    *parameter -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
}

fn expand_matrix(matrix: &[Vec<f32>], input_repeat: usize, output_repeat: usize) -> Vec<Vec<f32>> {
    let mut expanded = Vec::with_capacity(matrix.len() * output_repeat);
    for row in matrix {
        for _ in 0..output_repeat {
            let mut new_row = Vec::with_capacity(row.len() * input_repeat);
            for &weight in row {
                for _ in 0..input_repeat { new_row.push(weight / input_repeat as f32); }
            }
            expanded.push(new_row);
        }
    }
    expanded
}

fn repeat_values(values: &[f32], repeat: usize) -> Vec<f32> {
    values.iter().flat_map(|&value| std::iter::repeat(value).take(repeat)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_layers_are_swiglu_and_train() {
        let mut network = Network::new(&[2, 8, 1], 42).unwrap();
        assert!(network.layers[0].is_swiglu());
        assert!(!network.layers[1].is_swiglu());
        let before = network.forward(&[0.2, 0.8]).unwrap();
        let loss = network.train(&[0.2, 0.8], &[0.7], 0.01).unwrap();
        let after = network.forward(&[0.2, 0.8]).unwrap();
        assert!(loss.is_finite());
        assert_ne!(before, after);
    }


    #[test]
    fn adamw_keeps_moments_across_updates_and_resets_after_expansion() {
        let mut network = Network::new(&[2, 8, 1], 123).unwrap();
        network.train(&[0.2, 0.8], &[0.9], 0.001).unwrap();
        assert_eq!(network.adamw.step, 1);
        assert!(network.adamw.moments[0].weight_m.iter().flatten().any(|v| *v != 0.0));
        network.train(&[0.8, 0.2], &[0.1], 0.001).unwrap();
        assert_eq!(network.adamw.step, 2);
        network.expand_hidden(2).unwrap();
        assert_eq!(network.adamw.step, 0);
    }

    #[test]
    fn expansion_preserves_swiglu_function() {
        let mut network = Network::new(&[2, 4, 3, 1], 7).unwrap();
        let inputs = [[0.0, 0.0], [0.2, 0.8], [1.0, -0.5], [2.0, 3.0]];
        let before: Vec<_> = inputs.iter().map(|x| network.forward(x).unwrap()).collect();
        network.expand_hidden(3).unwrap();
        for (input, expected) in inputs.iter().zip(before.iter()) {
            let actual = network.forward(input).unwrap();
            assert!((actual[0] - expected[0]).abs() < 1e-5);
        }
    }
}
