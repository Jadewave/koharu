//! Retained rendering of one semantic Koharu page.

mod bubble;
mod config;
mod error;
// The typesetter is upstream's, whole; what the renderer doesn't call is left in place.
#[allow(dead_code)]
mod fonts;
mod frame;
mod images;
#[allow(dead_code)]
mod model;
mod renderer;
mod script;
#[allow(dead_code)]
mod text;
mod text_renderer;
mod types;
pub mod typeset;

pub use config::TypesettingConfig;
pub use error::{Error, Result};
pub use frame::{
    Frame, ImageKind, ImageMetadata, Layer, LayerKind, Presentation, RasterImage, RenderBounds,
    RenderDependency, RenderDiagnostic, RetentionStats, TextMetadata,
};
pub use renderer::Renderer;
pub use types::{
    FontFace, FontFamily, FontMetadata, FontRange, FontSource, FontStyle, TextAlign, WritingMode,
};
