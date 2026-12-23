//! A family's preview, which the font list shows: its name set in it, as a WebP.

use anyhow::Result;

use super::{Font, catalog, library};

/// A family's preview: a bundled family has a WebP of its own; an installed family's regular
/// face is for the renderer to set its name in.
pub(crate) enum Preview {
    Webp(Vec<u8>),
    Installed(Box<Font>),
}

/// `family`'s preview.
pub(crate) async fn preview(family: &str) -> Result<Preview> {
    let family = family.to_owned();
    tokio::task::spawn_blocking(move || {
        if let Some(bundled) = catalog::family(&family)? {
            return catalog::preview(bundled).map(Preview::Webp);
        }
        let font = library::with(|library| library.family(&family))?;
        Ok(Preview::Installed(Box::new(font)))
    })
    .await?
}
