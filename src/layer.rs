use crate::activation::{sigmoid, sigmoid_derivative_from_output};

#[derive(Clone, Debug)]
pub struct DenseLayer {
    /// One row per output neuron; one column per input neuron.
    pub weights: Vec<Vec<f32>>,
    pub biases: Vec<f32>,
}

impl DenseLayer {
    pub fn new(input_size: usize, output_size: usize, rng: &mut crate::network::Rng) -> Self {
        let scale = (2.0 / input_size as f32).sqrt();
        let weights = (0..output_size)
            .map(|_| (0..input_size).map(|_| rng.range(-scale, scale)).collect())
            .collect();

        Self { weights, biases: vec![0.0; output_size] }
    }

    pub fn forward(&self, input: &[f32]) -> Vec<f32> {
        self.weights
            .iter()
            .zip(self.biases.iter())
            .map(|(row, bias)| {
                let sum: f32 = row.iter().zip(input.iter()).map(|(w, x)| w * x).sum();
                sigmoid(sum + bias)
            })
            .collect()
    }

    pub fn output_delta(output: f32, target: f32) -> f32 {
        (output - target) * sigmoid_derivative_from_output(output)
    }
}
