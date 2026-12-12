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
pub struct Network {
    pub layers: Vec<DenseLayer>,
    input_size: usize,
    output_size: usize,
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

        Ok(Self { layers, input_size: sizes[0], output_size: *sizes.last().unwrap() })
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

        for layer_index in (0..last).rev() {
            let next_layer = &self.layers[layer_index + 1];
            let next_delta = &deltas[layer_index + 1];
            let current_layer = &self.layers[layer_index];
            let (gate_pre, value_pre) = caches[layer_index].as_ref().expect("hidden layers are SwiGLU");
            let mut delta = vec![0.0; gate_pre.len()];

            for neuron in 0..gate_pre.len() {
                let mut propagated = 0.0;
                for (next_neuron, &next_d) in next_delta.iter().enumerate() {
                    let gate_weight = next_layer.weights[next_neuron][neuron];
                    if let (Some(value_weights), Some(value_biases)) =
                        (&next_layer.value_weights, &next_layer.value_biases) {
                        let _ = value_biases;
                        let gate_activation = crate::layer::silu(gate_pre[neuron]);
                        let _ = gate_activation;
                        // Propagate through both branches of the next SwiGLU block below.
                        propagated += gate_weight * next_d;
                        let _ = value_weights;
                    } else {
                        propagated += gate_weight * next_d;
                    }
                }
                let _ = current_layer;
                delta[neuron] = propagated;
            }
            deltas[layer_index] = delta;
        }

        // Backpropagate hidden SwiGLU blocks from the output layer toward the input.
        // Store separate gate/value deltas for each hidden layer.
        let mut gate_deltas: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        let mut value_deltas: Vec<Vec<f32>> = vec![Vec::new(); self.layers.len()];
        for layer_index in (0..last).rev() {
            let layer = &self.layers[layer_index];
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
                let (_, next_value_pre) = caches[layer_index + 1].as_ref().unwrap();
                (0..gate_pre.len()).map(|neuron| {
                    next.weights.iter().enumerate().map(|(out, row)| {
                        row[neuron] * next_gate[out]
                            + next.value_weights.as_ref().unwrap()[out][neuron] * next_value[out]
                    }).sum::<f32>()
                }).collect()
            };

            let _ = value_pre;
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

        for layer_index in 0..self.layers.len() {
            let previous = &activations[layer_index];
            let layer = &mut self.layers[layer_index];
            if layer.is_swiglu() {
                for neuron in 0..layer.weights.len() {
                    for (weight, &x) in layer.weights[neuron].iter_mut().zip(previous.iter()) {
                        *weight -= learning_rate * gate_deltas[layer_index][neuron] * x;
                    }
                    layer.biases[neuron] -= learning_rate * gate_deltas[layer_index][neuron];
                }
                let value_weights = layer.value_weights.as_mut().unwrap();
                let value_biases = layer.value_biases.as_mut().unwrap();
                for neuron in 0..value_weights.len() {
                    for (weight, &x) in value_weights[neuron].iter_mut().zip(previous.iter()) {
                        *weight -= learning_rate * value_deltas[layer_index][neuron] * x;
                    }
                    value_biases[neuron] -= learning_rate * value_deltas[layer_index][neuron];
                }
            } else {
                for neuron in 0..layer.weights.len() {
                    for (weight, &x) in layer.weights[neuron].iter_mut().zip(previous.iter()) {
                        *weight -= learning_rate * deltas[layer_index][neuron] * x;
                    }
                    layer.biases[neuron] -= learning_rate * deltas[layer_index][neuron];
                }
            }
        }

        Ok(loss)
    }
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
