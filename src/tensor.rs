//! Small row-major matrix type used by Cortex Z.

#[derive(Clone, Debug)]
pub struct Tensor {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Tensor {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err("tensor dimensions do not match data length".into());
        }
        Ok(Self { rows, cols, data })
    }

    pub fn rows(&self) -> usize { self.rows }
    pub fn cols(&self) -> usize { self.cols }

    pub fn get(&self, row: usize, col: usize) -> f32 {
        self.data[row * self.cols + col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: f32) {
        self.data[row * self.cols + col] = value;
    }

    pub fn as_slice(&self) -> &[f32] { &self.data }

    pub fn mat_vec(&self, vector: &[f32]) -> Result<Vec<f32>, String> {
        if vector.len() != self.cols {
            return Err(format!("matrix expects {} values, got {}", self.cols, vector.len()));
        }

        let mut output = vec![0.0; self.rows];
        for (row, value) in output.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (col, x) in vector.iter().enumerate() {
                sum += self.get(row, col) * x;
            }
            *value = sum;
        }
        Ok(output)
    }
}
