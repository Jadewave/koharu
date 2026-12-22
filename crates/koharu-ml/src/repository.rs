//! A Hugging Face repository pinned to one commit, whose files are fetched once into the store.

use std::path::PathBuf;

use anyhow::{Result, anyhow};
use futures::future::try_join_all;
use koharu_runtime::HuggingFaceFile;

/// A model repository at a full commit hash.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Repository {
    id: &'static str,
    commit: &'static str,
}

impl Repository {
    pub(crate) const fn model(id: &'static str, commit: &'static str) -> Self {
        Self { id, commit }
    }

    /// The local paths of `files`, downloaded together when they are not in the store yet.
    pub(crate) async fn resolve<const N: usize>(&self, files: [&'static str; N]) -> Result<[PathBuf; N]> {
        let paths = try_join_all(
            files
                .into_iter()
                .map(|file| HuggingFaceFile::pinned(self.id, self.commit, file).resolve()),
        )
        .await?;
        paths
            .try_into()
            .map_err(|_| anyhow!("the store returned a different number of files than asked"))
    }
}
