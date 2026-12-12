use crate::brain::Brain;

/// A collection of independently trainable copies of one neural core.
///
/// Clones begin with identical architecture and weights. Train them separately
/// with different experiences to let each core specialize.
pub struct CoreBank {
    cores: Vec<Brain>,
}

impl CoreBank {
    /// Start with one core.
    pub fn new(core: Brain) -> Self {
        Self { cores: vec![core] }
    }

    /// Copy the selected core, including its current learned weights and biases.
    /// The new copy can then be trained independently.
    pub fn duplicate(&mut self, source_index: usize) -> Result<usize, String> {
        let copy = self.cores.get(source_index)
            .ok_or_else(|| format!("core {source_index} does not exist"))?
            .clone();

        self.cores.push(copy);
        Ok(self.cores.len() - 1)
    }

    /// Duplicate every core that existed when this method was called.
    /// Returns the number of new cores created.
    pub fn duplicate_all(&mut self) -> usize {
        let original_count = self.cores.len();
        let copies: Vec<Brain> = self.cores[..original_count].to_vec();
        self.cores.extend(copies);
        original_count
    }

    pub fn len(&self) -> usize {
        self.cores.len()
    }

    pub fn is_empty(&self) -> bool {
        self.cores.is_empty()
    }

    /// Run every core and average their output vectors.
    pub fn think(&self, input: &[f32]) -> Result<Vec<f32>, String> {
        if self.cores.is_empty() {
            return Err("core bank is empty".into());
        }

        let mut combined: Option<Vec<f32>> = None;
        for core in &self.cores {
            let output = core.try_think(input)?;
            match &mut combined {
                Some(sum) => {
                    if sum.len() != output.len() {
                        return Err("cores have incompatible output sizes".into());
                    }
                    for (total, value) in sum.iter_mut().zip(output) {
                        *total += value;
                    }
                }
                None => combined = Some(output),
            }
        }

        let mut result = combined.expect("non-empty core bank");
        for value in &mut result {
            *value /= self.cores.len() as f32;
        }
        Ok(result)
    }

    /// Train exactly one core, allowing copies to specialize independently.
    pub fn learn_core(
        &mut self,
        core_index: usize,
        input: &[f32],
        target: &[f32],
    ) -> Result<f32, String> {
        self.cores.get_mut(core_index)
            .ok_or_else(|| format!("core {core_index} does not exist"))?
            .try_learn(input, target)
    }

    /// Train every core on the same sample.
    pub fn learn_all(&mut self, input: &[f32], target: &[f32]) -> Result<Vec<f32>, String> {
        self.cores.iter_mut()
            .map(|core| core.try_learn(input, target))
            .collect()
    }
}
