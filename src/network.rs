use crate::layer::DenseLayer;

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

    pub fn new_with_linear_output(sizes: &[usize], seed: u64, linear_output: bool) -> Result<Self, String> {
        if sizes.len() < 2 || sizes.iter().any(|&n| n == 0) {
            return Err("network needs at least two non-zero layer sizes".into());
        }

        let mut rng = Rng::new(seed);
        let mut layers = Vec::with_capacity(sizes.len() - 1);
        let last = sizes.len() - 2;
        for (index, pair) in sizes.windows(2).enumerate() {
            layers.push(DenseLayer::new(pair[0], pair[1], &mut rng, linear_output && index == last));
        }

        Ok(Self {
            layers,
            input_size: sizes[0],
            output_size: *sizes.last().unwrap(),
        })
    }

    /// Widen every hidden layer while preserving the network's initial output.
    pub fn expand_hidden(&mut self, factor: usize) -> Result<(), String> {
        if factor < 2 {
            return Err("expansion factor must be at least 2".into());
        }
        if self.layers.len() < 2 {
            return Err("network needs a hidden layer to expand".into());
        }

        let last = self.layers.len() - 1;
        let mut expanded = Vec::with_capacity(self.layers.len());

        for (index, old) in self.layers.iter().enumerate() {
            let input_repeat = if index == 0 { 1 } else { factor };
            let output_repeat = if index == last { 1 } else { factor };
            let mut weights = Vec::with_capacity(old.weights.len() * output_repeat);
            let mut biases = Vec::with_capacity(old.biases.len() * output_repeat);

            for (row, &bias) in old.weights.iter().zip(old.biases.iter()) {
                for _ in 0..output_repeat {
                    let mut new_row = Vec::with_capacity(row.len() * input_repeat);
                    for &weight in row {
                        for _ in 0..input_repeat {
                            new_row.push(weight / input_repeat as f32);
                        }
                    }
                    weights.push(new_row);
                    biases.push(bias);
                }
            }
            expanded.push(DenseLayer { weights, biases, linear: old.linear });
        }

        self.layers = expanded;
        self.output_size = self.layers[last].biases.len();
        Ok(())
    }

    pub fn parameter_count(&self) -> usize {
        self.layers.iter()
            .map(|layer| layer.biases.len()
                + layer.weights.iter().map(|row| row.len()).sum::<usize>())
            .sum()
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
        for layer in &self.layers {
            values = layer.forward(&values);
        }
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
        if target.iter().any(|value| !value.is_finite()) {
            return Err("training target contains a non-finite value".into());
        }

        let mut activations = vec![input.to_vec()];
        for layer in &self.layers {
            let next = layer.forward(activations.last().unwrap());
            activations.push(next);
        }

        let prediction = activations.last().unwrap();
        let loss = prediction.iter().zip(target.iter())
            .map(|(y, t)| (y - t).powi(2))
            .sum::<f32>() / target.len() as f32;

        let mut deltas = vec![Vec::new(); self.layers.len()];
        let last = self.layers.len() - 1;
        deltas[last] = prediction.iter().zip(target.iter())
            .map(|(&y, &t)| self.layers[last].output_delta(y, t) * (2.0 / target.len() as f32))
            .collect();

        for layer_index in (0..last).rev() {
            let next_layer = &self.layers[layer_index + 1];
            let next_delta = &deltas[layer_index + 1];
            let current_output = &activations[layer_index + 1];
            let current_layer = &self.layers[layer_index];

            deltas[layer_index] = (0..current_output.len()).map(|neuron| {
                let propagated: f32 = next_layer.weights.iter()
                    .zip(next_delta.iter())
                    .map(|(weights, delta)| weights[neuron] * delta)
                    .sum();
                propagated * current_layer.input_derivative(current_output[neuron])
            }).collect();
        }

        for layer_index in 0..self.layers.len() {
            let previous = &activations[layer_index];
            let layer = &mut self.layers[layer_index];
            for neuron in 0..layer.weights.len() {
                for (weight, &input_value) in layer.weights[neuron].iter_mut().zip(previous.iter()) {
                    *weight -= learning_rate * deltas[layer_index][neuron] * input_value;
                }
                layer.biases[neuron] -= learning_rate * deltas[layer_index][neuron];
            }
        }

        Ok(loss)
    }
}
