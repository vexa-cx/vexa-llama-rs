//! Unicode 16 canonical normalization, from src/unicode.cpp.
//! Tables are sorted triples of little-endian u32 values.
fn find(table: &[u8], a: u32, b: Option<u32>) -> Option<(u32, u32)> {
    let mut lo = 0;
    let mut hi = table.len() / 12;
    while lo < hi {
        let mid = (lo + hi) / 2;
        let word = |i: usize| {
            let p = mid * 12 + i;
            u32::from_le_bytes([table[p], table[p + 1], table[p + 2], table[p + 3]])
        };
        match (word(0), b.map(|_| word(4))).cmp(&(a, b)) {
            std::cmp::Ordering::Less => lo = mid + 1,
            std::cmp::Ordering::Greater => hi = mid,
            std::cmp::Ordering::Equal => return Some((word(4), word(8))),
        }
    }
    None
}
fn class(c: u32) -> u32 {
    find(include_bytes!("combining_class.bin"), c, None).map_or(0, |p| p.0)
}
fn decompose(c: u32, out: &mut Vec<u32>) {
    if (0xac00..=0xd7a3).contains(&c) {
        let n = c - 0xac00;
        out.extend([0x1100 + n / 588, 0x1161 + n % 588 / 28]);
        if n % 28 != 0 {
            out.push(0x11a7 + n % 28)
        }
    } else if let Some((a, b)) = find(include_bytes!("decomposition.bin"), c, None) {
        decompose(a, out);
        if b != 0 {
            decompose(b, out)
        }
    } else {
        out.push(c)
    }
}
fn compose(a: u32, b: u32) -> Option<u32> {
    match (a, b) {
        (0x1100..=0x1112, 0x1161..=0x1175) => Some(0xac00 + ((a - 0x1100) * 21 + b - 0x1161) * 28),
        (0xac00..=0xd7a3, 0x11a8..=0x11c2) if (a - 0xac00) % 28 == 0 => Some(a + b - 0x11a7),
        _ => find(include_bytes!("composition.bin"), a, Some(b)).map(|p| p.1),
    }
}
// mirrors: src/unicode.cpp::unicode_cpts_normalize_nfc
pub(super) fn normalize(text: &str) -> String {
    let mut points = Vec::new();
    for c in text.chars() {
        decompose(c as u32, &mut points)
    }
    for run in points.split_mut(|&c| class(c) == 0) {
        run.sort_by_key(|&c| class(c))
    }
    let mut out = Vec::new();
    let mut starter = 0;
    let mut last = 0;
    for c in points {
        let current = class(c);
        if !out.is_empty() && (last == 0 || last < current) {
            if let Some(combined) = compose(out[starter], c) {
                out[starter] = combined;
                continue;
            }
        }
        if current == 0 {
            starter = out.len()
        }
        out.push(c);
        last = current;
    }
    out.into_iter().filter_map(char::from_u32).collect()
}
