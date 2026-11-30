use koharu_ml::koharu_layout_highres::{rooms, straddles};
use kurbo::{BezPath, Shape as _};

use super::{
    model::{Page, Role},
    simplify::simplified,
};

/// Block `block`'s room in balloon `balloon` of `page`, simplified: the layout model's split of
/// the outline among the source boxes of the texts standing in it. Those are its own and any other
/// whose box reaches in, such as a remark written over its edge, which a later layer's clean-up
/// would otherwise cover the balloon's lines with. None for such a remark, written across the edge
/// of a balloon others stand in, which is lettered as a free text is: its share is its source's
/// narrow box. It reaches `past` beyond the lines splitting it from the others' shares.
pub(super) fn room(page: &Page, balloon: usize, block: usize, past: f64) -> Option<BezPath> {
    let outline = &page.balloons[balloon];
    // The balloon's own texts, in order, then the page's others whose boxes reach into it.
    let mut found: Vec<(usize, kurbo::Rect)> = page
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, text)| text.role == Role::Text && text.balloon == Some(balloon))
        .filter_map(|(index, text)| Some((index, text.source.bounds()?)))
        .collect();
    let own = found.len();
    let at = found.iter().position(|(index, _)| *index == block);
    let reach = outline.bounding_box();
    for (index, rect) in page
        .blocks
        .iter()
        .enumerate()
        .filter(|(_, text)| text.role == Role::Text)
        .filter_map(|(index, text)| Some((index, text.source.bounds()?)))
    {
        if !found[..own].iter().any(|(mine, _)| *mine == index)
            && rect.intersect(reach).area() > 0.0
        {
            found.push((index, rect));
        }
    }
    let groups: Vec<Vec<kurbo::Rect>> = found.iter().map(|(_, rect)| vec![*rect]).collect();
    let at = at?;
    if groups.len() > 1 && straddles(outline, &groups[at]) {
        return None;
    }
    rooms(outline, &groups, past)
        .into_iter()
        .nth(at)
        .map(simplified)
}
