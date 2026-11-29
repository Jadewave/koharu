//! manga-ocr-ar-experimental: crop-level OCR for Japanese manga. A 12-layer
//! MonkeyOCRv2-B vision tower's states at every depth are fused into one
//! memory, which a single-block autoregressive decoder reads, its output
//! weights tied to the token embedding. The checkpoint is licensed
//! CC BY-NC-SA 4.0.
//!
//! Upstream:
//! https://huggingface.co/muscgab/manga-ocr-ar-experimental/tree/20208154a8d34dc6e5fc13ba81bc35f0a2f1a26e

mod config;
mod model;
mod processor;

use anyhow::{Context, Result};
use image::DynamicImage;
use koharu_torch::Device;

use crate::backend::TryIntoDevice;

use self::{
    config::Config,
    model::Model,
    processor::{Vocabulary, preprocess},
};

crate::model_repository!("muscgab/manga-ocr-ar-experimental" @ "20208154a8d34dc6e5fc13ba81bc35f0a2f1a26e" {
    CONFIG = "config.json",
    WEIGHTS = "model.safetensors",
    VOCABULARY = "vocab.json",
});

/// Upstream `MangaOCR.__call__`'s default.
const BATCH_SIZE: usize = 64;

#[derive(Debug)]
pub struct MangaOcrAr {
    model: Model,
    patch_budget: i64,
    vocabulary: Vocabulary,
}

impl MangaOcrAr {
    pub async fn load(device: crate::Device) -> Result<Self> {
        let device: Device = device.try_into_device()?;
        let config_path = CONFIG
            .resolve()
            .await
            .context("failed to resolve manga-ocr-ar's config")?;
        let weights_path = WEIGHTS
            .resolve()
            .await
            .context("failed to resolve manga-ocr-ar's weights")?;
        let vocabulary_path = VOCABULARY
            .resolve()
            .await
            .context("failed to resolve manga-ocr-ar's vocabulary")?;
        let config: Config = serde_json::from_slice(&std::fs::read(&config_path)?)?;
        let vocabulary: Vocabulary = serde_json::from_slice(&std::fs::read(&vocabulary_path)?)?;

        let mut model = Model::new(&config, vocabulary.len(), device)?;
        model.load(&weights_path)?;
        Ok(Self {
            model,
            patch_budget: config.patch_budget,
            vocabulary,
        })
    }

    /// The text of each crop.
    pub fn inference(&self, images: &[DynamicImage]) -> Result<Vec<String>> {
        koharu_torch::no_grad(|| {
            let mut texts = Vec::with_capacity(images.len());
            for images in images.chunks(BATCH_SIZE) {
                let crops = images
                    .iter()
                    .map(|image| preprocess(image, self.patch_budget))
                    .collect::<Result<Vec<_>>>()?;
                let token_ids = self.model.generate(&crops)?;
                texts.extend(token_ids.iter().map(|ids| self.vocabulary.decode(ids)));
            }
            Ok(texts)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::MangaOcrAr;

    #[tokio::test]
    #[ignore = "downloads the checkpoint and requires the LibTorch runtime"]
    async fn checkpoint_matches_upstream_text() -> anyhow::Result<()> {
        crate::init().await?;
        let model = MangaOcrAr::load(crate::Device::cuda(0)).await?;
        let input =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("benches/fixtures/ocr/title.png");
        let text = model.inference(&[image::open(input)?])?;
        // Verified against the pinned upstream `MangaOCR` on the identical
        // fixture crop.
        assert_eq!(text, ["対策委員会です!"]);
        Ok(())
    }
}
