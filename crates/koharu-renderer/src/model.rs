//! What the typesetter reads of a text: its content, style, and frame. The
//! shapes are those of a Koharu text layer, as plain values.

use std::ops::Range;

pub use icu_locale_core::LanguageIdentifier;
use kurbo::BezPath;
use vello::peniko::color::{AlphaColor, Srgb};

/// An sRGB colour with straight alpha.
pub type Color = AlphaColor<Srgb>;

/// An sRGB colour with straight alpha, each component from 0 to 1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rgba(pub [f32; 4]);

impl From<Rgba> for Color {
    fn from(Rgba(components): Rgba) -> Self {
        Self::new(components)
    }
}

impl From<Color> for Rgba {
    fn from(color: Color) -> Self {
        Self(color.components)
    }
}

/// A glyph of a run, positioned in the text's own coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glyph {
    pub id: u32,
    pub x: f32,
    pub y: f32,
}

/// A rectangle in page pixels, for text frames.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(test, derive(serde::Deserialize), serde(deny_unknown_fields))]
pub struct Bounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl From<Bounds> for kurbo::Rect {
    fn from(bounds: Bounds) -> Self {
        Self::new(
            bounds.x,
            bounds.y,
            bounds.x + bounds.width,
            bounds.y + bounds.height,
        )
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Direction {
    #[default]
    Horizontal,
    Vertical,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Align {
    #[default]
    Start,
    Center,
    End,
    Justify,
}

/// How a box's text meets the box.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(test, derive(serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum Fit {
    /// Text that would overflow shrinks just enough to fit, down to half its size.
    #[default]
    Shrink,
    /// The set size always.
    None,
    /// The box keeps its inline size, and its block size follows the text, growing away from its
    /// anchor.
    Grow,
    /// Text grows or shrinks to the largest size the box holds: it shrinks as `Shrink` does down
    /// to half its size, and then on until it fits.
    Best,
}

/// How a path's text meets the path: as a box's, but a path never grows.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(test, derive(serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum PathFit {
    #[default]
    Shrink,
    None,
    Best,
}

/// Where the lines sit along a frame's block axis, which follows the writing direction.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[cfg_attr(test, derive(serde::Deserialize), serde(rename_all = "snake_case"))]
pub enum Anchor {
    #[default]
    Start,
    Center,
    End,
}

/// A closed path in SVG path data.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(test, derive(serde::Deserialize), serde(try_from = "String"))]
pub struct Path(String);

impl TryFrom<String> for Path {
    type Error = String;

    fn try_from(data: String) -> Result<Self, String> {
        BezPath::from_svg(&data).map_err(|error| format!("invalid path data: {error}"))?;
        Ok(Self(data))
    }
}

impl From<BezPath> for Path {
    fn from(path: BezPath) -> Self {
        Self(path.to_svg())
    }
}

impl From<&Path> for BezPath {
    fn from(path: &Path) -> Self {
        Self::from_svg(&path.0).expect("a path parses, as it did when it was made")
    }
}

/// Where a text lays out.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(
    test,
    derive(serde::Deserialize),
    serde(rename_all = "snake_case", deny_unknown_fields)
)]
pub enum Frame {
    /// Point text: the line grows as it is typed.
    #[default]
    Point,
    /// Paragraph text wrapping inside a box, in the text's own coordinates.
    Box {
        bounds: Bounds,
        #[cfg_attr(test, serde(default))]
        fit: Fit,
        #[cfg_attr(test, serde(default))]
        anchor: Anchor,
    },
    /// Text filling a closed path, in the text's own coordinates.
    Path {
        path: Path,
        #[cfg_attr(test, serde(default))]
        fit: PathFit,
        #[cfg_attr(test, serde(default))]
        anchor: Anchor,
        /// The air between the text and the path in ems, as CSS's `shape-padding: 1em`, so it
        /// shrinks with the text.
        #[cfg_attr(test, serde(default = "one_em"))]
        inset: f64,
    },
}

#[cfg(test)]
fn one_em() -> f64 {
    Frame::DEFAULT_INSET
}

impl Frame {
    /// A path frame's inset unless one is given: Comicraft's letter width of air.
    pub const DEFAULT_INSET: f64 = 1.0;
}

/// Character values; each is also a mark key on a span, and a mark wins for its span.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CharStyle {
    pub family: Option<String>,
    pub weight: Option<u16>,
    pub italic: Option<bool>,
    pub size: Option<f64>,
    pub fill: Option<Rgba>,
    pub stroke: Option<Rgba>,
    pub stroke_width: Option<f64>,
    /// How the characters stand in a vertical column.
    pub orientation: Option<Orientation>,
    /// The mark set beside each character.
    pub emphasis: Option<Emphasis>,
}

/// How characters stand in a vertical column: `Mixed` turns Latin letters and digits sideways and
/// stands the rest upright, short numbers and `!?` runs in one cell; `Upright` stands every
/// character one under another; `Sideways` turns them all a quarter clockwise, as one line; and
/// `TateChuYoko` sets them side by side in one upright cell.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Orientation {
    #[default]
    Mixed,
    Upright,
    Sideways,
    TateChuYoko,
}

/// An emphasis mark, CSS's `text-emphasis-style` shapes, each filled or open.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Emphasis {
    #[default]
    None,
    Dot,
    OpenDot,
    Circle,
    OpenCircle,
    DoubleCircle,
    OpenDoubleCircle,
    Triangle,
    OpenTriangle,
    Sesame,
    OpenSesame,
}

impl Emphasis {
    /// The character its mark is, as CSS names each; `None` for none.
    #[must_use]
    pub fn mark(self) -> Option<char> {
        Some(match self {
            Self::None => return None,
            Self::Dot => '•',
            Self::OpenDot => '◦',
            Self::Circle => '●',
            Self::OpenCircle => '○',
            Self::DoubleCircle => '◉',
            Self::OpenDoubleCircle => '◎',
            Self::Triangle => '▲',
            Self::OpenTriangle => '△',
            Self::Sesame => '﹅',
            Self::OpenSesame => '﹆',
        })
    }
}

impl CharStyle {
    /// These values, with `base`'s where these have none.
    #[must_use]
    pub fn or(&self, base: &Self) -> Self {
        Self {
            family: self.family.clone().or_else(|| base.family.clone()),
            weight: self.weight.or(base.weight),
            italic: self.italic.or(base.italic),
            size: self.size.or(base.size),
            fill: self.fill.or(base.fill),
            stroke: self.stroke.or(base.stroke),
            stroke_width: self.stroke_width.or(base.stroke_width),
            orientation: self.orientation.or(base.orientation),
            emphasis: self.emphasis.or(base.emphasis),
        }
    }
}

/// A text's character and paragraph values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TextStyle {
    pub chars: CharStyle,
    /// A paragraph key: style only, never a mark.
    pub align: Option<Align>,
    /// A paragraph key: a multiple of each line's largest size.
    pub line_height: Option<f64>,
}

/// A string with its character marks and its ruby.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Span {
    pub insert: String,
    pub attributes: CharStyle,
    /// The small text set beside `insert`, such as its reading. Neighbouring spans with the same
    /// ruby are one base, which it's set over once.
    pub ruby: Option<String>,
}

/// Text as spans in order, each with its marks.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RichText(pub Vec<Span>);

impl RichText {
    /// The plain text.
    #[must_use]
    pub fn text(&self) -> String {
        self.0.iter().map(|span| span.insert.as_str()).collect()
    }

    /// Each ruby with its base, the UTF-8 offsets it's set over, in text order.
    #[must_use]
    pub fn ruby(&self) -> Vec<(Range<usize>, &str)> {
        let mut start = 0;
        let mut bases: Vec<(Range<usize>, &str)> = Vec::new();
        for span in &self.0 {
            let range = start..start + span.insert.len();
            start = range.end;
            let Some(ruby) = &span.ruby else { continue };
            match bases.last_mut() {
                Some((base, text)) if base.end == range.start && text == ruby => {
                    base.end = range.end;
                }
                _ => bases.push((range, ruby)),
            }
        }
        bases
    }
}

#[cfg(test)]
impl RichText {
    /// The spans' parts within `range`, UTF-8 offsets on character boundaries.
    fn slice(&self, range: Range<usize>) -> impl Iterator<Item = Span> + '_ {
        let mut start = 0;
        self.0.iter().filter_map(move |span| {
            let (from, to) = (start, start + span.insert.len());
            start = to;
            let (cut_from, cut_to) = (range.start.max(from), range.end.min(to));
            (cut_from < cut_to).then(|| Span {
                insert: span.insert[cut_from - from..cut_to - from].to_owned(),
                attributes: span.attributes.clone(),
                ruby: span.ruby.clone(),
            })
        })
    }

    /// `range`'s characters with `patch`'s values over their marks.
    #[must_use]
    pub fn marked(&self, range: Range<usize>, patch: &CharStyle) -> Self {
        let restyled = self.slice(range.clone()).map(|span| Span {
            attributes: patch.or(&span.attributes),
            ..span
        });
        Self(
            self.slice(0..range.start)
                .chain(restyled)
                .chain(self.slice(range.end..usize::MAX))
                .collect(),
        )
    }

    /// `range`'s characters as one base with `ruby` over them, or with none.
    #[must_use]
    pub fn annotated(&self, range: Range<usize>, ruby: Option<&str>) -> Self {
        let touched = self
            .ruby()
            .into_iter()
            .filter(|(base, _)| base.start < range.end && range.start < base.end)
            .fold(range.clone(), |touched, (base, _)| {
                touched.start.min(base.start)..touched.end.max(base.end)
            });
        let with = |range: Range<usize>, ruby: Option<&str>| {
            let ruby = ruby.map(str::to_owned);
            self.slice(range).map(move |span| Span {
                ruby: ruby.clone(),
                ..span
            })
        };
        Self(
            self.slice(0..touched.start)
                .chain(with(touched.start..range.start, None))
                .chain(with(range.clone(), ruby))
                .chain(with(range.end..touched.end, None))
                .chain(self.slice(touched.end..usize::MAX))
                .collect(),
        )
    }
}

impl From<&str> for RichText {
    fn from(text: &str) -> Self {
        Self(match text.is_empty() {
            true => Vec::new(),
            false => vec![Span {
                insert: text.to_owned(),
                ..Span::default()
            }],
        })
    }
}

/// Styled text in a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Text {
    pub content: RichText,
    pub style: TextStyle,
    pub frame: Frame,
    pub direction: Direction,
    /// A BCP 47 tag; `und` when undetermined.
    pub language: LanguageIdentifier,
    /// Where the frame's own coordinates lie on the page.
    pub transform: kurbo::Affine,
}

impl Text {
    /// Where its frame lies on the page, its transform applied; `None` for point text.
    #[must_use]
    pub fn bounds(&self) -> Option<kurbo::Rect> {
        use kurbo::Shape as _;
        let rect = match &self.frame {
            Frame::Point => return None,
            Frame::Box { bounds, .. } => kurbo::Rect::from(*bounds),
            Frame::Path { path, .. } => BezPath::from(path).bounding_box(),
        };
        Some(self.transform.transform_rect_bbox(rect))
    }

    /// Its place and style without its words or their language: what a translation starts as,
    /// from its source, so new lettering lies where the original did.
    #[must_use]
    pub fn blank(&self) -> Self {
        Self {
            content: RichText::default(),
            language: LanguageIdentifier::UNKNOWN,
            ..self.clone()
        }
    }
}

/// Empty point text in an undetermined language.
impl Default for Text {
    fn default() -> Self {
        Self {
            content: RichText::default(),
            style: TextStyle::default(),
            frame: Frame::default(),
            direction: Direction::default(),
            language: LanguageIdentifier::UNKNOWN,
            transform: kurbo::Affine::IDENTITY,
        }
    }
}
