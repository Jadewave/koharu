//! The only file that touches ONNX Runtime.
//!
//! VietOCR is published as an ONNX encoder/decoder pair, so it runs on ONNX Runtime instead of a
//! LibTorch port, like `pp_ocr_v6_manga`. The runtime library is loaded dynamically
//! (`load-dynamic`): place `libonnxruntime.so` next to the executable or point `ORT_DYLIB_PATH`
//! at it.
//!
//! The graphs are FP16 inside but take and return `f32` tensors; inputs are bound by position, so
//! graph input names do not matter.

use std::path::Path;

use anyhow::Result;

/// The encoder output `[steps, batch, d_model]`, copied out of the runtime so that every decoding
/// step can feed it back.
pub(super) struct Memory {
    pub(super) shape: [i64; 3],
    pub(super) values: Vec<f32>,
}

pub(super) struct OnnxSession {
    #[cfg(feature = "vietocr-handwriting")]
    inner: std::sync::Mutex<ort::session::Session>,
}

impl std::fmt::Debug for OnnxSession {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("OnnxSession")
    }
}

#[cfg(feature = "vietocr-handwriting")]
impl OnnxSession {
    pub(super) fn load(path: &Path) -> Result<Self> {
        use anyhow::anyhow;

        let path = path.to_owned();
        // With `load-dynamic`, a missing library panics inside `ort` rather than
        // returning an error; surface it as an ordinary load failure.
        let session = std::panic::catch_unwind(move || {
            ort::session::Session::builder().and_then(|builder| builder.commit_from_file(&path))
        })
        .map_err(|_| {
            anyhow!(
                "failed to load the ONNX Runtime library (libonnxruntime.so); \
                 put it next to the executable or set ORT_DYLIB_PATH"
            )
        })?
        .map_err(|error| anyhow!("failed to create the ONNX Runtime session: {error}"))?;
        Ok(Self {
            inner: std::sync::Mutex::new(session),
        })
    }

    /// Runs the encoder on one `[1, 3, 32, width]` image.
    pub(super) fn encode(&self, shape: [i64; 4], data: Vec<f32>) -> Result<Memory> {
        use anyhow::anyhow;

        let tensor = ort::value::Tensor::from_array((shape, data))
            .map_err(|error| anyhow!("failed to build the encoder input: {error}"))?;
        let mut session = self
            .inner
            .lock()
            .map_err(|_| anyhow!("ONNX Runtime session lock is poisoned"))?;
        let outputs = session
            .run(ort::inputs![tensor])
            .map_err(|error| anyhow!("VietOCR encoder inference failed: {error}"))?;
        let (output_shape, values) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow!("failed to read the encoder output as f32: {error}"))?;
        let dimensions = output_shape.iter().copied().collect::<Vec<i64>>();
        let shape: [i64; 3] = dimensions
            .try_into()
            .map_err(|dimensions: Vec<i64>| {
                anyhow!("VietOCR encoder returned {dimensions:?}, expected [steps, batch, d_model]")
            })?;
        Ok(Memory {
            shape,
            values: values.to_vec(),
        })
    }

    /// Runs one decoding step: the tokens so far (`[T, 1]`) and the encoder memory give the logits
    /// of the next token.
    pub(super) fn decode(&self, tokens: &[i64], memory: &Memory) -> Result<Vec<f32>> {
        use anyhow::anyhow;

        let tokens = ort::value::Tensor::from_array(([tokens.len() as i64, 1_i64], tokens.to_vec()))
            .map_err(|error| anyhow!("failed to build the decoder tokens: {error}"))?;
        let memory = ort::value::Tensor::from_array((memory.shape, memory.values.clone()))
            .map_err(|error| anyhow!("failed to build the decoder memory: {error}"))?;
        let mut session = self
            .inner
            .lock()
            .map_err(|_| anyhow!("ONNX Runtime session lock is poisoned"))?;
        let outputs = session
            .run(ort::inputs![tokens, memory])
            .map_err(|error| anyhow!("VietOCR decoder inference failed: {error}"))?;
        let (_, logits) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|error| anyhow!("failed to read the decoder output as f32: {error}"))?;
        Ok(logits.to_vec())
    }
}

#[cfg(not(feature = "vietocr-handwriting"))]
impl OnnxSession {
    pub(super) fn load(_path: &Path) -> Result<Self> {
        anyhow::bail!("koharu-ml was built without the `vietocr-handwriting` feature")
    }

    pub(super) fn encode(&self, _shape: [i64; 4], _data: Vec<f32>) -> Result<Memory> {
        anyhow::bail!("koharu-ml was built without the `vietocr-handwriting` feature")
    }

    pub(super) fn decode(&self, _tokens: &[i64], _memory: &Memory) -> Result<Vec<f32>> {
        anyhow::bail!("koharu-ml was built without the `vietocr-handwriting` feature")
    }
}
