use crate::network::Network;

/// High-level learning interface. Environments will eventually talk to Brain
/// through observations, actions, and rewards.
#[derive(Clone)]
pub struct Brain {
    network: Network,
    learning_rate: f32,
}

impl Brain {
    pub fn new(layer_sizes: &[usize], learning_rate: f32, seed: u64) -> Self {
        Self::build(layer_sizes, learning_rate, seed, false)
    }

    /// Construct a brain with an unrestricted linear output layer.
    /// Use this for values such as Q(s, a), which can be negative or exceed 1.
    pub fn new_linear_output(layer_sizes: &[usize], learning_rate: f32, seed: u64) -> Self {
        Self::build(layer_sizes, learning_rate, seed, true)
    }

    fn build(layer_sizes: &[usize], learning_rate: f32, seed: u64, linear_output: bool) -> Self {
        Self {
            network: Network::new_with_linear_output(layer_sizes, seed, linear_output)
                .expect("invalid network architecture"),
            learning_rate,
        }
    }

    pub fn try_think(&self, observation: &[f32]) -> Result<Vec<f32>, String> {
        self.network.forward(observation)
    }

    pub fn think(&self, observation: &[f32]) -> Vec<f32> {
        self.try_think(observation).expect("invalid observation size")
    }

    pub fn try_learn(&mut self, observation: &[f32], target: &[f32]) -> Result<f32, String> {
        self.network.train(observation, target, self.learning_rate)
    }

    pub fn learn(&mut self, observation: &[f32], target: &[f32]) -> f32 {
        self.try_learn(observation, target).expect("invalid training sample")
    }

    pub fn expand_capacity(&mut self, factor: usize) -> Result<(), String> {
        self.network.expand_hidden(factor)
    }

    pub fn parameter_count(&self) -> usize {
        self.network.parameter_count()
    }

    pub fn layer_sizes(&self) -> Vec<usize> {
        self.network.layer_sizes()
    }

    pub fn average_loss<const N: usize>(&self, samples: &[([f32; 2], [f32; N])]) -> f32 {
        let mut total = 0.0;
        for (input, target) in samples {
            let output = self.think(input);
            total += output.iter().zip(target.iter()).map(|(y, t)| (y - t).powi(2)).sum::<f32>()
                / target.len() as f32;
        }
        total / samples.len() as f32
    }
}
