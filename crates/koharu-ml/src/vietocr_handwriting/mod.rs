//! VietOCR Vietnamese handwriting: a `vgg_transformer` fine-tuned on Vietnamese handwritten
//! lines, run on ONNX Runtime.
//!
//! Upstream: <https://huggingface.co/vudang449/vietocr-vietnamese-handwriting> (Apache-2.0),
//! pinned to the commit below. The architecture and training recipe come from
//! <https://github.com/pbcquoc/vietocr>. The model reads exactly one text line: a VGG-19-BN
//! encoder turns a `[1, 3, 32, W]` image into a memory sequence and a transformer decoder emits
//! one token per step, starting from `<sos>` and stopping at `<eos>`.
//!
//! Intentional divergences from the model card's reference snippet, kept here so they can be
//! revisited:
//! - Koharu hands over a whole text block, so the block is first split into lines (see
//!   [`lines`]) and the recognized lines are joined with spaces.
//! - Decoding is capped at 128 tokens per line like the snippet, and ties between logits go to
//!   the first index, which is what `argmax` does there.
//! - The model card trains on widths rounded up to a multiple of 40 with white padding, but its
//!   inference snippet does not pad; this port follows the snippet.
//! - The decoder is not cached: every step runs over all tokens so far, exactly as the exported
//!   graph expects.

mod lines;
mod preprocess;
mod session;
mod vocab;

use anyhow::{Context, Result, ensure};
use image::{DynamicImage, RgbImage};

use self::{
    session::{Memory, OnnxSession},
    vocab::{EOS, SOS, Vocabulary},
};

// The FP16 files are used: their inputs and outputs are still `f32`, and they are a quarter of
// the size of a checkpoint.
crate::model_repository!("vudang449/vietocr-vietnamese-handwriting" @ "f1973b930f907c378f6e3152ce9d8658724b228a" {
    ENCODER = "encoder_fp16.onnx",
    DECODER = "decoder_fp16.onnx",
    VOCABULARY = "vocab.txt",
});

/// The longest line the decoder is allowed to write.
const MAX_TOKENS: usize = 128;

#[derive(Debug)]
pub struct VietOcrHandwriting {
    encoder: OnnxSession,
    decoder: OnnxSession,
    vocabulary: Vocabulary,
}

impl VietOcrHandwriting {
    /// Runs on the CPU through ONNX Runtime; `device` is accepted to keep the lifecycle of every
    /// model the same.
    pub async fn load(_device: crate::Device) -> Result<Self> {
        let (encoder_path, decoder_path, vocabulary_path) = tokio::try_join!(
            async {
                ENCODER
                    .resolve()
                    .await
                    .context("failed to resolve the VietOCR encoder")
            },
            async {
                DECODER
                    .resolve()
                    .await
                    .context("failed to resolve the VietOCR decoder")
            },
            async {
                VOCABULARY
                    .resolve()
                    .await
                    .context("failed to resolve the VietOCR vocabulary")
            },
        )?;

        let vocabulary = Vocabulary::parse(
            &std::fs::read_to_string(&vocabulary_path)
                .with_context(|| format!("failed to read {}", vocabulary_path.display()))?,
        )?;
        let encoder = OnnxSession::load(&encoder_path)
            .with_context(|| format!("failed to load {}", encoder_path.display()))?;
        let decoder = OnnxSession::load(&decoder_path)
            .with_context(|| format!("failed to load {}", decoder_path.display()))?;
        Ok(Self {
            encoder,
            decoder,
            vocabulary,
        })
    }

    /// Reads one text-block crop and returns its lines, top to bottom, joined with spaces. A crop
    /// without ink reads as an empty string.
    pub fn inference(&self, image: &DynamicImage) -> Result<String> {
        let mut texts = Vec::new();
        for line in lines::split_lines(&image.to_rgb8()) {
            let text = self.read_line(&line)?;
            let text = text.trim();
            if !text.is_empty() {
                texts.push(text.to_owned());
            }
        }
        Ok(texts.join(" "))
    }

    /// Reads one line image.
    fn read_line(&self, line: &RgbImage) -> Result<String> {
        let Some((width, input)) = preprocess::line_tensor(line) else {
            return Ok(String::new());
        };
        let memory = self
            .encoder
            .encode([1, 3, i64::from(preprocess::HEIGHT), i64::from(width)], input)?;
        ensure!(
            memory.shape[1] == 1,
            "VietOCR encoder returned batch size {}, expected 1",
            memory.shape[1]
        );
        self.decode(&memory)
    }

    /// Greedy autoregressive decoding from `<sos>` until `<eos>` or the token limit.
    fn decode(&self, memory: &Memory) -> Result<String> {
        let mut tokens = vec![SOS];
        for _ in 0..MAX_TOKENS {
            let logits = self.decoder.decode(&tokens, memory)?;
            ensure!(
                logits.len() == self.vocabulary.len(),
                "VietOCR decoder returned {} logits for a vocabulary of {}",
                logits.len(),
                self.vocabulary.len()
            );
            let next = argmax(&logits);
            if next == EOS {
                break;
            }
            tokens.push(next);
        }
        Ok(self.vocabulary.decode(&tokens[1..]))
    }
}

/// The index of the first largest value, like `numpy.argmax`.
fn argmax(values: &[f32]) -> i64 {
    let mut best = 0;
    for (index, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = index;
        }
    }
    best as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[0.1, 0.9, 0.9, 0.3]), 1);
        assert_eq!(argmax(&[2.0]), 0);
    }

    #[tokio::test]
    #[ignore = "downloads the checkpoint and needs libonnxruntime"]
    async fn reads_a_blank_crop_without_failing() {
        let model = VietOcrHandwriting::load(crate::Device::cpu()).await.unwrap();
        let text = model.inference(&DynamicImage::new_rgb8(200, 80)).unwrap();
        assert!(text.is_empty());
    }
}
