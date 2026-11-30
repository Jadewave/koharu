//! What placement reads of a page: its balloons, its panels, and its blocks with where their
//! sources lie. A plain value, so that placing a page needs no scene.

use koharu_renderer::typeset::Text;
use koharu_scene::EntityId;
use kurbo::{BezPath, Rect};

/// What a block is: lettering to translate, or a sound effect drawn into the art.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Role {
    Text,
    Sfx,
}

/// A text of the page with its source's place and style.
#[derive(Clone, Debug)]
pub struct Block {
    pub id: EntityId,
    pub role: Role,
    /// The balloon it stands in, by its place in `Page::balloons`.
    pub balloon: Option<usize>,
    /// The panel it stands in, by its place in `Page::panels`.
    pub panel: Option<usize>,
    /// Where its source lies and how it's lettered: the frame in its own coordinates, and the
    /// transform that takes them onto the page.
    pub source: Text,
}

/// A page as placement reads it.
#[derive(Clone, Debug, Default)]
pub struct Page {
    pub width: f64,
    pub height: f64,
    /// The outline of each balloon.
    pub balloons: Vec<BezPath>,
    /// The bounds of each panel.
    pub panels: Vec<Rect>,
    pub blocks: Vec<Block>,
}
