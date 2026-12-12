use crate::activation::sigmoid;

#[derive(Clone, Debug)]
pub struct DenseLayer {
    /// SwiGLU gate projection weights (or the sole projection for an output layer).
    pub weights: Vec<Vec<f32>>,
    pub biases: Vec<f32>,
    /// SwiGLU value projection. Present on hidden layers.
    pub value_weights: Option<Vec<Vec<f32>>>,
    pub value_biases: Option<Vec<f32>>,
    /// Linear output is useful for regression and Q-value estimation.
    pub linear: bool,
}

impl DenseLayer {
    pub fn new(input_size: usize, output_size: usize, rng: &mut crate::network::Rng, linear: bool) -> Self {
        let scale = (2.0 / input_size as f32).sqrt();
        let weights = random_matrix(input_size, output_size, scale, rng);
        Self { weights, biases: vec![0.0; output_size], value_weights: None, value_biases: None, linear }
    }

    /// Build a hidden SwiGLU layer: SiLU(xW+b) * (xV+c).
    pub fn new_swiglu(input_size: usize, output_size: usize, rng: &mut crate::network::Rng) -> Self {
        let scale = (1.0 / input_size as f32).sqrt();
        Self {
            weights: random_matrix(input_size, output_size, scale, rng),
            biases: vec![0.0; output_size],
            value_weights: Some(random_matrix(input_size, output_size, scale, rng)),
            value_biases: Some(vec![0.0; output_size]),
            linear: false,
        }
    }

    pub fn is_swiglu(&self) -> bool {
        self.value_weights.is_some()
    }

    /// Returns (output, optional (gate preactivation, value projection)).
    pub fn forward_cached(&self, input: &[f32]) -> (Vec<f32>, Option<(Vec<f32>, Vec<f32>)>) {
        let gate: Vec<f32> = self.weights.iter().zip(self.biases.iter())
            .map(|(row, bias)| row.iter().zip(input.iter()).map(|(w, x)| w * x).sum::<f32>() + bias)
            .collect();

        if let (Some(value_weights), Some(value_biases)) = (&self.value_weights, &self.value_biases) {
            let value: Vec<f32> = value_weights.iter().zip(value_biases.iter())
                .map(|(row, bias)| row.iter().zip(input.iter()).map(|(w, x)| w * x).sum::<f32>() + bias)
                .collect();
            let output = gate.iter().zip(value.iter())
                .map(|(&g, &v)| silu(g) * v)
                .collect();
            (output, Some((gate, value)))
        } else {
            let output = gate.iter().map(|&v| if self.linear { v } else { sigmoid(v) }).collect();
            (output, None)
        }
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        self.forward_cached(input).0
    }
}

fn random_matrix(input_size: usize, output_size: usize, scale: f32, rng: &mut crate::network::Rng) -> Vec<Vec<f32>> {
    (0..output_size)
        .map(|_| (0..input_size).map(|_| rng.range(-scale, scale)).collect())
        .collect()
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn silu_derivative(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}
