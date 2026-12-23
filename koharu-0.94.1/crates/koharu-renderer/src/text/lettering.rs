//! Where a layout's characters lie, line by line, as a render laid them out. Offsets are UTF-8 offsets into the text's characters;
//! "along" is a line's own axis, across the column in vertical text.

use std::ops::Range;

/// One line of a layout as typing sees it.
pub(crate) struct LineMap {
    /// Its characters, its trailing white space and line break included.
    pub text: Range<usize>,
    /// Where its visible characters end, before that white space.
    pub visible: usize,
    /// Where its pen starts along it, after its alignment.
    pub start: f32,
    /// Its box across the lines.
    pub top: f32,
    pub pitch: f32,
    /// Its visible clusters, in text order.
    pub clusters: Vec<Cluster>,
}

/// A cluster: characters that shape into glyphs together.
pub(crate) struct Cluster {
    pub text: Range<usize>,
    /// Where its glyphs lie along the line.
    pub along: Range<f32>,
    pub rtl: bool,
}

/// A glyph as placing its line gave it: its cluster offset, where it lies
/// along the line, and whether its run is right to left.
pub(crate) type PlacedGlyph = (usize, Range<f32>, bool);

impl LineMap {
    /// A line from the glyphs placing it gave.
    pub(crate) fn new(
        text: Range<usize>,
        visible: usize,
        start: f32,
        (top, pitch): (f32, f32),
        mut glyphs: Vec<PlacedGlyph>,
    ) -> Self {
        glyphs.sort_by_key(|glyph| glyph.0);
        let mut clusters: Vec<Cluster> = Vec::new();
        for (at, along, rtl) in glyphs {
            match clusters.last_mut() {
                Some(last) if last.text.start == at => {
                    last.along = last.along.start.min(along.start)..last.along.end.max(along.end);
                }
                _ => clusters.push(Cluster {
                    text: at..at,
                    along,
                    rtl,
                }),
            }
        }
        // Each cluster runs to the next one's start, the last to the visible
        // end.
        let ends: Vec<usize> = clusters
            .iter()
            .skip(1)
            .map(|cluster| cluster.text.start)
            .chain([visible])
            .collect();
        for (cluster, end) in clusters.iter_mut().zip(ends) {
            cluster.text.end = end.max(cluster.text.start);
        }
        Self {
            text,
            visible,
            start,
            top,
            pitch,
            clusters,
        }
    }

    /// Where a caret at `offset` stands along the line: within its cluster
    /// by its share of the cluster's characters, before the first cluster at
    /// its leading edge, and past the visible text at the last one's trailing
    /// edge.
    fn along(&self, offset: usize) -> f32 {
        if let Some(cluster) = self
            .clusters
            .iter()
            .find(|cluster| cluster.text.contains(&offset))
        {
            return cluster.within(offset);
        }
        match (self.clusters.first(), self.clusters.last()) {
            (Some(first), _) if offset < first.text.start => first.edge(true),
            (_, Some(last)) => last.edge(false),
            _ => self.start,
        }
    }

    /// The cluster edge nearest `along`, as an offset.
    fn nearest(&self, along: f32) -> usize {
        self.clusters
            .iter()
            .flat_map(|cluster| {
                [
                    (cluster.text.start, cluster.edge(true)),
                    (cluster.text.end, cluster.edge(false)),
                ]
            })
            .min_by(|a, b| (a.1 - along).abs().total_cmp(&(b.1 - along).abs()))
            .map_or(self.text.start, |(offset, _)| offset)
    }
}

impl Cluster {
    /// Its leading edge, where its text starts, or its trailing one.
    fn edge(&self, leading: bool) -> f32 {
        match self.rtl == leading {
            true => self.along.end,
            false => self.along.start,
        }
    }

    /// Where `offset`, within it, stands: from its leading edge by its share
    /// of the characters, which splits a ligature evenly.
    fn within(&self, offset: usize) -> f32 {
        let share = (offset - self.text.start) as f32 / self.text.len().max(1) as f32;
        let width = self.along.end - self.along.start;
        match self.rtl {
            true => self.along.end - share * width,
            false => self.along.start + share * width,
        }
    }
}
