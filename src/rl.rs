//! Small experience-replay Q-learning agent.
//!
//! This is a CPU baseline, not a full deep-Q implementation: it uses a
//! periodically synchronized target network, epsilon-greedy actions, and
//! replayed one-step TD targets. Environments supply observations and rewards.

use crate::brain::Brain;
use std::collections::VecDeque;

#[derive(Clone, Debug)]
pub struct Experience {
    pub state: Vec<f32>,
    pub action: usize,
    pub reward: f32,
    pub next_state: Vec<f32>,
    pub terminal: bool,
}

pub struct ReplayBuffer {
    entries: VecDeque<Experience>,
    capacity: usize,
    rng_state: u64,
}

impl ReplayBuffer {
    pub fn new(capacity: usize, seed: u64) -> Result<Self, String> {
        if capacity == 0 {
            return Err("replay capacity must be greater than zero".into());
        }
        Ok(Self {
            entries: VecDeque::with_capacity(capacity),
            capacity,
            rng_state: if seed == 0 { 0xA076_1D64_78BD_642F } else { seed },
        })
    }

    pub fn push(&mut self, experience: Experience) {
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(experience);
    }

    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }

    fn next_u64(&mut self) -> u64 {
        self.rng_state ^= self.rng_state >> 12;
        self.rng_state ^= self.rng_state << 25;
        self.rng_state ^= self.rng_state >> 27;
        self.rng_state.wrapping_mul(0x2545_F491_4F6D_DD1D)
    }

    /// Uniform sample without replacement.
    pub fn sample(&mut self, count: usize) -> Vec<Experience> {
        let mut indices: Vec<usize> = (0..self.entries.len()).collect();
        let take = count.min(indices.len());
        for i in 0..take {
            let remaining = indices.len() - i;
            let j = i + (self.next_u64() as usize % remaining);
            indices.swap(i, j);
        }
        indices.into_iter().take(take)
            .map(|index| self.entries[index].clone())
            .collect()
    }
}

pub struct QAgent {
    policy: Brain,
    target: Brain,
    replay: ReplayBuffer,
    action_count: usize,
    gamma: f32,
    batch_size: usize,
    target_sync_interval: u64,
    updates: u64,
}

impl QAgent {
    pub fn new(
        layer_sizes: &[usize],
        learning_rate: f32,
        gamma: f32,
        replay_capacity: usize,
        batch_size: usize,
        target_sync_interval: u64,
        seed: u64,
    ) -> Result<Self, String> {
        if layer_sizes.len() < 2 || layer_sizes[0] == 0 || *layer_sizes.last().unwrap() == 0 {
            return Err("Q-agent needs non-zero input and output layers".into());
        }
        if !(0.0..=1.0).contains(&gamma) {
            return Err("gamma must be between 0 and 1".into());
        }
        if batch_size == 0 || target_sync_interval == 0 {
            return Err("batch size and target sync interval must be positive".into());
        }
        let policy = Brain::new(layer_sizes, learning_rate, seed);
        let target = policy.clone();
        Ok(Self {
            policy,
            target,
            replay: ReplayBuffer::new(replay_capacity, seed.wrapping_add(1))?,
            action_count: *layer_sizes.last().unwrap(),
            gamma,
            batch_size,
            target_sync_interval,
            updates: 0,
        })
    }

    pub fn action_count(&self) -> usize { self.action_count }
    pub fn replay_len(&self) -> usize { self.replay.len() }
    pub fn parameter_count(&self) -> usize { self.policy.parameter_count() }

    pub fn q_values(&self, state: &[f32]) -> Result<Vec<f32>, String> {
        self.policy.try_think(state)
    }

    /// Choose the best action, or explore with probability epsilon.
    pub fn act(&self, state: &[f32], epsilon: f32, random_value: f32) -> Result<usize, String> {
        if !(0.0..=1.0).contains(&epsilon) || !(0.0..=1.0).contains(&random_value) {
            return Err("epsilon and random_value must be between 0 and 1".into());
        }
        let values = self.q_values(state)?;
        if random_value < epsilon {
            // Deterministic exploration value supplied by the caller.
            let slot = ((random_value / epsilon.max(f32::EPSILON)) * self.action_count as f32)
                .floor() as usize;
            return Ok(slot.min(self.action_count - 1));
        }
        values.iter().enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(index, _)| index)
            .ok_or_else(|| "agent has no available actions".into())
    }

    pub fn remember(&mut self, experience: Experience) -> Result<(), String> {
        if experience.action >= self.action_count {
            return Err(format!("action {} is outside 0..{}", experience.action, self.action_count));
        }
        if !experience.reward.is_finite()
            || experience.state.iter().chain(experience.next_state.iter()).any(|v| !v.is_finite()) {
            return Err("experience contains a non-finite value".into());
        }
        self.replay.push(experience);
        Ok(())
    }

    /// Perform one minibatch of one-step Q-learning updates.
    /// Returns None until a full batch is available.
    pub fn learn_from_replay(&mut self) -> Result<Option<f32>, String> {
        if self.replay.len() < self.batch_size {
            return Ok(None);
        }
        let batch = self.replay.sample(self.batch_size);
        let mut total_loss = 0.0;

        for item in batch {
            let current = self.policy.try_think(&item.state)?;
            if item.action >= current.len() {
                return Err("experience action does not match network outputs".into());
            }
            let mut target_values = current;
            let bootstrap = if item.terminal {
                0.0
            } else {
                self.target.try_think(&item.next_state)?
                    .into_iter().fold(f32::NEG_INFINITY, f32::max)
            };
            let td_target = (item.reward + self.gamma * bootstrap).clamp(0.0, 1.0);
            target_values[item.action] = td_target;
            total_loss += self.policy.try_learn(&item.state, &target_values)?;
        }

        self.updates += 1;
        if self.updates % self.target_sync_interval == 0 {
            self.target = self.policy.clone();
        }
        Ok(Some(total_loss / self.batch_size as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_buffer_keeps_newest_entries_and_samples() {
        let mut replay = ReplayBuffer::new(2, 7).unwrap();
        for action in 0..3 {
            replay.push(Experience {
                state: vec![action as f32], action, reward: 0.0,
                next_state: vec![0.0], terminal: true,
            });
        }
        assert_eq!(replay.len(), 2);
        assert_eq!(replay.sample(5).len(), 2);
    }

    #[test]
    fn agent_learns_after_batch_is_full() {
        let mut agent = QAgent::new(&[2, 8, 2], 0.1, 0.9, 32, 2, 4, 42).unwrap();
        assert!(agent.learn_from_replay().unwrap().is_none());
        for _ in 0..2 {
            agent.remember(Experience {
                state: vec![1.0, 0.0], action: 0, reward: 1.0,
                next_state: vec![0.0, 1.0], terminal: true,
            }).unwrap();
        }
        assert!(agent.learn_from_replay().unwrap().is_some());
    }
}
