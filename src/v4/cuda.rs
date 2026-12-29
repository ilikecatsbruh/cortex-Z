//! CUDA runtime and first fused activation kernel for Cortex Z V4.
//! This module is compiled only with the `cuda` Cargo feature.

use std::sync::Arc;
use cudarc::{
    driver::{CudaContext, CudaModule, CudaStream, LaunchConfig},
    nvrtc::compile_ptx,
};

const KERNELS: &str = r#"
extern "C" __global__ void swiglu_f32(
    float* out,
    const float* gate,
    const float* up,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float x = gate[i];
        float sigmoid = 1.0f / (1.0f + expf(-x));
        out[i] = (x * sigmoid) * up[i];
    }
}
"#;

pub struct CudaBackend {
    context: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
}

impl CudaBackend {
    pub fn new(device_ordinal: usize) -> Result<Self, String> {
        let context = CudaContext::new(device_ordinal)
            .map_err(|e| format!("could not initialize CUDA device {device_ordinal}: {e}"))?;
        let stream = context.default_stream();
        let ptx = compile_ptx(KERNELS)
            .map_err(|e| format!("NVRTC kernel compilation failed: {e}"))?;
        let module = context.load_module(ptx)
            .map_err(|e| format!("could not load Cortex Z CUDA kernels: {e}"))?;
        Ok(Self { context, stream, _module: module })
    }

    pub fn device_summary(&self) -> Result<String, String> {
        let name = self.context.name().map_err(|e| e.to_string())?;
        let total = self.context.total_mem().map_err(|e| e.to_string())?;
        let (major, minor) = self.context.compute_capability().map_err(|e| e.to_string())?;
        let (free, _) = self.context.mem_get_info().map_err(|e| e.to_string())?;
        Ok(format!(
            "CUDA device {}: {} | compute capability {}.{} | VRAM {:.2} GiB total, {:.2} GiB free",
            self.context.ordinal(), name, major, minor,
            total as f64 / 2_f64.powi(30), free as f64 / 2_f64.powi(30)
        ))
    }

    /// Runs the V4 fused SwiGLU activation kernel on one-dimensional FP32 buffers.
    /// The caller owns the inputs; output is copied back for this correctness smoke test.
    pub fn swiglu(&self, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
        if gate.len() != up.len() {
            return Err("SwiGLU gate and up tensors must have identical lengths".into());
        }
        if gate.is_empty() {
            return Ok(Vec::new());
        }
        if gate.len() > u32::MAX as usize {
            return Err("SwiGLU smoke kernel currently supports at most u32::MAX elements".into());
        }

        let gate_device = self.stream.clone_htod(gate).map_err(|e| e.to_string())?;
        let up_device = self.stream.clone_htod(up).map_err(|e| e.to_string())?;
        let mut output = self.stream.alloc_zeros::<f32>(gate.len())
            .map_err(|e| e.to_string())?;

        let function = self._module.load_function("swiglu_f32")
            .map_err(|e| e.to_string())?;
        let n = gate.len() as u64;
        let mut launch = self.stream.launch_builder(&function);
        launch.arg(&mut output);
        launch.arg(&gate_device);
        launch.arg(&up_device);
        launch.arg(&n);
        unsafe {
            launch.launch(LaunchConfig::for_num_elems(gate.len() as u32))
                .map_err(|e| e.to_string())?;
        }
        self.stream.clone_dtoh(&output).map_err(|e| e.to_string())
    }
}
