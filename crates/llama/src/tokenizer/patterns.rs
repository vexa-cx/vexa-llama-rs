//! Additional split patterns from llama_vocab_get_bpe_pre.
use super::flags;
pub(super) fn cjk(c: char) -> bool {
    matches!(c,'一'..='龥'|'぀'..='ヿ')
}
pub(super) fn asian(c: char) -> bool {
    matches!(c,'一'..='鿿'|'㐀'..='䶿'|'豈'..='﫿'|'぀'..='ヿ'|'･'..='ﾟ'|'⼀'..='⿟'|'เ'..='๿'|'຀'..='໿'|'ក'..='៿'|'က'..='႟'|'ᄀ'..='ᇿ')
}
pub(super) fn symbol(c: char) -> bool {
    flags(c) & 96 != 0
}
pub(super) fn nl(c: char) -> bool {
    matches!(c, '\n' | '\r')
}
pub(super) fn ws(c: char) -> bool {
    flags(c) & 256 != 0
}
pub(super) fn number(c: char) -> bool {
    flags(c) & 2 != 0
}
pub(super) fn letter(c: char) -> bool {
    flags(c) & 4 != 0
}
fn word(c: char) -> bool {
    flags(c) & 20 != 0
}
pub(super) fn run(s: &[char], f: impl Fn(char) -> bool) -> usize {
    s.iter().take_while(|&&ch| f(ch)).count()
}
// mirrors: src/unicode.cpp::unicode_regex_split_custom_afmoe
pub(super) fn right_digits(chars: &[char], cuts: &mut Vec<usize>, pre: &[u8]) {
    let mut i = 0;
    while i < chars.len() {
        if !number(chars[i]) {
            i += 1;
            continue;
        }
        let n = run(&chars[i..], number);
        let isolate = pre == b"afmoe" || (pre != b"raon" && chars[i].is_ascii_digit());
        if isolate {
            cuts.extend([i, i + n]);
        }
        cuts.extend((i + 1..=i + n).rev().step_by(3).skip(1));
        i += n
    }
    cuts.sort_unstable();
    cuts.dedup()
}
// mirrors: src/llama-vocab.cpp::llama_vocab_get_bpe_pre (DeepSeek V3 and Spark)
pub(super) fn deep(s: &[char], spark: bool) -> usize {
    let c = s[0];
    if number(c) {
        return if spark {
            1
        } else {
            run(&s[..s.len().min(3)], number)
        };
    }
    if c.is_ascii_punctuation() && s.get(1).is_some_and(char::is_ascii_alphabetic) {
        return 1 + run(&s[1..], |x| x.is_ascii_alphabetic());
    }
    let from =
        usize::from(!nl(c) && !letter(c) && !symbol(c) && s.get(1).is_some_and(|&x| word(x)));
    let n = run(&s[from..], word);
    if n > 0 {
        return from + n;
    }
    let from = usize::from(c == ' ' && s.get(1).is_some_and(|&x| symbol(x)));
    let n = from + run(&s[from..], symbol);
    if n > 0 {
        return if spark { n } else { n + run(&s[n..], nl) };
    }
    if spark && nl(c) {
        return 1;
    }
    let n = run(s, ws);
    if !spark {
        if let Some(i) = s[..n].iter().rposition(|&x| nl(x)) {
            return i + 1;
        }
    }
    if n > 0 {
        return if n < s.len() {
            n.saturating_sub(1).max(1)
        } else {
            n
        };
    }
    let n = run(s, |x| flags(x) & (256 | 96 | 20 | 2) == 0);
    if s.get(n).is_some_and(|&x| word(x)) {
        n.saturating_sub(1).max(1)
    } else {
        n.max(1)
    }
}

// mirrors: src/unicode.cpp::unicode_regex_split_custom_raon
pub(super) fn spaced(s: &[char], raon: bool) -> usize {
    let c = s[0];
    let start = usize::from(c == ' ');
    let plain = |x: char| letter(x) && (!raon || !cjk(x));
    if raon && s.get(start).is_some_and(|&x| cjk(x)) {
        return start + run(&s[start..], cjk);
    }
    let mut i = usize::from(
        !raon && !nl(c) && !number(c) && !letter(c) && s.get(1).is_some_and(|&x| plain(x)),
    );
    if raon {
        i = start
    }
    if s.get(i).is_some_and(|&x| plain(x)) {
        loop {
            i += 1;
            i += run(&s[i..], |x| flags(x) & 16 != 0);
            if s.get(i) == Some(&' ') && s.get(i + 1).is_some_and(|&x| plain(x)) {
                i += 1
            }
            if !s.get(i).is_some_and(|&x| plain(x)) {
                break;
            }
        }
        return i;
    }
    if number(c) {
        return if raon { run(s, number).min(3) } else { 1 };
    }
    let n = run(&s[start..], |x| flags(x) & (256 | 4 | 2) == 0);
    if n > 0 {
        let end = start + n;
        let suffix = run(&s[end..], |x| nl(x) || x == '/');
        return end + if raon { suffix } else { suffix.min(1) };
    }
    let count = run(s, ws);
    if let Some(pos) = s[..count].iter().rposition(|&x| nl(x)) {
        return pos + 1;
    }
    if count < s.len() {
        count.saturating_sub(1).max(1)
    } else {
        count.max(1)
    }
}
// mirrors: src/llama-vocab.cpp::llama_vocab_get_bpe_pre (CHAMELEON)
pub(super) fn chameleon(chars: &[char], cuts: &mut Vec<usize>) {
    let mut pos = 0;
    while pos < chars.len() {
        let s = &chars[pos..];
        let n = if s.starts_with(&['<', 's', 'e', 'n', 't', 'i', 'n', 'e', 'l', ':']) {
            let count = run(&s[10..], |x| x.is_ascii_digit());
            if count > 0 && s.get(10 + count) == Some(&'>') {
                11 + count
            } else {
                0
            }
        } else if s.starts_with(&['I', 'M', 'G', 'I', 'M', 'G']) {
            let count = run(&s[6..], |x| ('A'..='I').contains(&x));
            if (1..=4).contains(&count) && s.get(6 + count) == Some(&'Z') {
                7 + count
            } else {
                0
            }
        } else if s.starts_with(&[' '; 4]) {
            4
        } else if s.starts_with(&[' '; 2]) {
            2
        } else {
            usize::from(matches!(s[0], '\t' | '\n'))
        };
        if n > 0 {
            cuts.extend([pos, pos + n])
        }
        pos += n.max(1)
    }
    cuts.sort_unstable();
    cuts.dedup()
}
