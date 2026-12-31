use super::patterns as pat;
use super::{Vocab, bad, flags};
use std::{
    cmp::Reverse,
    collections::{BTreeSet, BinaryHeap},
    io::{Error, ErrorKind, Result},
};
// mirrors: src/unicode.cpp::unicode_byte_to_utf8
fn byte_char(b: u8) -> char {
    match b {
        33..=126 | 161..=172 | 174..=255 => b as char,
        _ => char::from_u32(
            256 + match b {
                0..=32 => b as u32,
                127..=160 => b as u32 - 94,
                _ => 67,
            },
        )
        .unwrap_or('�'),
    }
}
impl Vocab {
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_spm_session::tokenize
    pub(super) fn sentencepiece(
        &self,
        text: &str,
        out: &mut Vec<usize>,
        first: bool,
    ) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let mut escaped = text.replace(' ', "▁");
        if self.config.prefix
            && (first || !self.config.first)
            && !(self.config.first && escaped.starts_with('▁'))
        {
            escaped.insert(0, '▁')
        }
        self.merge(&escaped, false, out)
    }
    // mirrors: src/llama-vocab.cpp::llm_tokenizer_bpe_session::tokenize
    fn merge(&self, word: &str, bpe: bool, out: &mut Vec<usize>) -> Result<()> {
        let mut edges: BTreeSet<_> = word.char_indices().map(|(i, _)| i).collect();
        edges.insert(word.len());
        let bytes = word.as_bytes();
        let mut queue = BinaryHeap::new();
        let offer = |left: usize, mid: usize, end: usize, heap: &mut BinaryHeap<_>| {
            let priority = if bpe {
                let mut pair = Vec::with_capacity(end - left + 1);
                pair.extend(&bytes[left..mid]);
                pair.push(b' ');
                pair.extend(&bytes[mid..end]);
                self.config.merges.get(&pair).map(|&rank| -(rank as i64))
            } else {
                self.id(&bytes[left..end]).map(|id| {
                    let score = self.tokens()[id].score;
                    let bits = score.to_bits() as i32;
                    i64::from(bits ^ (((bits >> 31) as u32 >> 1) as i32))
                })
            };
            if let Some(p) = priority {
                heap.push((p, Reverse(left), mid, end))
            }
        };
        let initial: Vec<_> = edges.iter().copied().collect();
        for w in initial.windows(3) {
            offer(w[0], w[1], w[2], &mut queue)
        }
        while let Some((_, Reverse(left), mid, end)) = queue.pop() {
            if !edges.contains(&left) || !edges.contains(&end) || !edges.remove(&mid) {
                continue;
            }
            if let Some(&prev) = edges.range(..left).next_back() {
                offer(prev, left, end, &mut queue)
            }
            if let Some(&next) = edges.range(end + 1..).next() {
                offer(left, end, next, &mut queue)
            }
        }
        let mut start = 0;
        for end in edges.into_iter().skip(1) {
            let slice = &bytes[start..end];
            if let Some(id) = self.id(slice) {
                out.push(id)
            } else if bpe && self.config.pre != b"gemma4" {
                for c in word[start..end].chars() {
                    out.push(
                        self.id(c.encode_utf8(&mut [0; 4]).as_bytes())
                            .ok_or_else(|| bad("BPE fallback"))?,
                    )
                }
            } else {
                for &b in slice {
                    out.push(
                        self.id(format!("<0x{b:02X}>").as_bytes())
                            .or_else(|| self.id(&[b]))
                            .ok_or_else(|| bad("byte fallback"))?,
                    )
                }
            }
            start = end
        }
        Ok(())
    }
    pub(super) fn bpe(&self, text: &str, out: &mut Vec<usize>) -> Result<()> {
        let pre = self.config.pre.as_slice();
        let gemma = pre == b"gemma4";
        let canonical = (pre == b"raon").then(|| super::nfc::normalize(text));
        split(canonical.as_deref().unwrap_or(text), pre, |part| {
            let raw: String = part.iter().collect();
            let word = if gemma {
                raw
            } else {
                raw.bytes().map(byte_char).collect()
            };
            if let Some(id) = self.id(word.as_bytes()).filter(|_| {
                super::llama3(pre)
                    || matches!(
                        pre,
                        b"minicpm5"
                            | b"glm4"
                            | b"glm5"
                            | b"inkling2"
                            | b"granite-embed-multi-97m"
                            | b"nemotron-3.5-embed"
                            | b"youtu"
                            | b"tekken"
                            | b"pixtral"
                    )
                    || (gemma && word.starts_with('\n'))
            }) {
                out.push(id)
            } else {
                self.merge(&word, true, out)?
            }
            Ok(())
        })
    }
}
fn split(text: &str, pre: &[u8], mut emit: impl FnMut(&[char]) -> Result<()>) -> Result<()> {
    // Normalize only the split pattern. Model-specific BOS and merge flags
    // are handled by the vocabulary loader and BPE encoder.
    let pre: &[u8] = match pre {
        b"jina-es" | b"jina-de" | b"gigachat" | b"jina-v2-es" | b"jina-v2-de" | b"a.x-4.0"
        | b"jina-v1-en" | b"jina-v2-code" | b"olmo" | b"jais" | b"trillion"
        | b"granite-docling" | b"phi-2" | b"modern-bert" | b"mellum" | b"roberta-bpe" => b"gpt-2",
        b"lfm2" | b"smaug-bpe" | b"chatglm-bpe" | b"glm4" | b"glm5" | b"llama3" | b"llama-v3"
        | b"falcon3" | b"falcon-h1" | b"midm-2.0" | b"jina-v5-nano" => b"llama-bpe",
        b"nemotron-3.5-embed" => b"tekken",
        b"minimax-m2"
        | b"granite-embed-multi-97m"
        | b"llama4"
        | b"kanana2"
        | b"talkie"
        | b"inkling2" => b"gpt-4o",
        b"hunyuan" | b"solar-open" | b"grok-2" | b"deepseek-r1-qwen" | b"kormo" | b"f2llmv2"
        | b"megrez" | b"domyn-edge" => b"qwen2",
        b"codeshell" | b"smollm" | b"exaone" | b"mellum2" | b"minerva-7b" => b"starcoder",
        b"bailingmoe" | b"bailingmoe2" | b"llada-moe" => b"qwen2",
        _ => pre,
    };
    let gemma = pre == b"gemma4";
    let escaped;
    let text = if gemma {
        escaped = text.replace(' ', "▁");
        &escaped
    } else {
        text
    };
    let chars: Vec<_> = text.chars().collect();
    let mut cuts = vec![0, chars.len()];
    let number = |c: char| flags(c) & 2 != 0;
    let mut direct = gemma || matches!(pre, b"deepseek-llm" | b"deepseek-coder");
    match pre {
        b"chameleon" => {
            pat::chameleon(&chars, &mut cuts);
            isolate(
                &chars,
                &mut cuts,
                |c| number(c) || flags(c) & 32 != 0 || c.is_ascii_punctuation(),
                false,
                true,
            )
        }
        b"youtu" => {
            isolate(
                &chars,
                &mut cuts,
                |c| matches!(c,'가'..='힣'|'ㄱ'..='ㆎ'),
                false,
                false,
            );
            isolate(
                &chars,
                &mut cuts,
                |c| "！…“”‘’—：；，".contains(c) || matches!(c,'、'..='〿'|'︰'..='﹏'),
                false,
                false,
            );
            isolate(
                &chars,
                &mut cuts,
                |c| matches!(c, 'ㄅ'..='ㄯ'),
                false,
                false,
            );
            isolate(&chars, &mut cuts, pat::cjk, false, false)
        }
        b"raon" => pat::right_digits(&chars, &mut cuts, pre),
        b"exaone-moe" => {}

        b"deepseek-v3" | b"hy_v4" | b"joyai-llm" | b"hunyuan-dense" | b"spark2_5" => {
            isolate(&chars, &mut cuts, number, false, false);
            isolate(&chars, &mut cuts, pat::cjk, false, false);
        }
        b"afmoe" => {
            pat::right_digits(&chars, &mut cuts, pre);
            isolate(&chars, &mut cuts, pat::asian, false, false)
        }
        b"tiny_aya" | b"cohere2moe" => pat::right_digits(&chars, &mut cuts, pre),
        b"laguna" => isolate(&chars, &mut cuts, |c| c == '\n', false, false),
        b"minicpm5" => isolate(&chars, &mut cuts, number, false, false),
        b"k2-horizon" => {}

        b"poro-chat" | b"viking" | b"bloom" | b"gpt3-finnish" => {
            direct = true;
            let word = |c: char| flags(c) & 256 == 0 && !"()|.,!?…。，、।۔،".contains(c);
            let mut i = 0;
            while i < chars.len() {
                if word(chars[i]) {
                    cuts.push(if i > 0 && chars[i - 1] == ' ' {
                        i - 1
                    } else {
                        i
                    });
                    while i < chars.len() && word(chars[i]) {
                        i += 1
                    }
                    cuts.push(i);
                } else {
                    i += 1
                }
            }
            cuts.sort_unstable();
            cuts.dedup();
            if pre == b"viking" {
                isolate(&chars, &mut cuts, number, false, true)
            }
        }
        b"superbpe" => {
            direct = true;
            isolate(&chars, &mut cuts, number, false, false);
            let mut extra = vec![];
            for w in cuts.windows(2) {
                if chars[w[0]..w[1]].iter().all(char::is_ascii_digit) {
                    let mut end = w[1];
                    while end - w[0] > 3 {
                        end -= 3;
                        extra.push(end)
                    }
                }
            }
            cuts.extend(extra);
            cuts.sort_unstable();
        }
        b"stablelm2" | b"seed-coder" | b"ufakzeka" | b"bilge" => {}

        b"tekken" | b"pixtral" | b"gpt-4o" => {}
        b"flint" => {
            isolate(&chars, &mut cuts, number, false, false);
            isolate(
                &chars,
                &mut cuts,
                |c| matches!(c,'一'..='龥'|'぀'..='ヿ'),
                false,
                false,
            )
        }
        b"gemma4" => isolate(&chars, &mut cuts, |c| c == '\n', false, false),
        b"deepseek-coder" | b"deepseek-llm" => {
            let coder = pre == b"deepseek-coder";
            isolate(&chars, &mut cuts, |c| matches!(c, '\n' | '\r'), false, true);
            isolate(
                &chars,
                &mut cuts,
                |c| {
                    if coder {
                        flags(c) & 4 != 0
                    } else {
                        super::deepseek::LETTERS
                            .iter()
                            .any(|&(a, b)| (a..=b).contains(&(c as u32)))
                    }
                },
                true,
                false,
            );
            isolate(
                &chars,
                &mut cuts,
                |c| {
                    if coder {
                        flags(c) & 32 != 0
                    } else {
                        matches!(c,'!'..='/'|':'..='~'|'！'..='／'|'：'..='～'|'‘'..='‟'|'　'..='。')
                    }
                },
                true,
                false,
            );
            if !coder {
                let mut ends = vec![];
                for w in cuts.windows(2) {
                    let mut e = w[1];
                    while e > w[0] && flags(chars[e - 1]) & 256 != 0 {
                        e -= 1
                    }
                    ends.push(e)
                }
                cuts.extend(ends);
                cuts.sort_unstable();
                cuts.dedup()
            }
            isolate(
                &chars,
                &mut cuts,
                |c| matches!(c,'ࠀ'..='龥'|'가'..='\u{d7ff}'),
                false,
                false,
            );
            isolate(&chars, &mut cuts, number, false, coder);
        }
        b"starcoder" | b"refact" | b"command-r" => isolate(&chars, &mut cuts, number, false, true),
        b"falcon" | b"" | b"default" => isolate(
            &chars,
            &mut cuts,
            |c| flags(c) & 32 != 0 || "$+<=>^~|".contains(c) || (c == '`' && pre == b"falcon"),
            false,
            false,
        ),
        b"llama-bpe" | b"qwen2" | b"qwen35" | b"gpt-2" | b"mpt" => {}
        _ => {
            return Err(Error::new(
                ErrorKind::Unsupported,
                format!("pre-tokenizer {}", String::from_utf8_lossy(pre)),
            ));
        }
    }

    for w in cuts.windows(2) {
        let span = &chars[w[0]..w[1]];
        let mut start = 0;
        while start < span.len() {
            let end = if direct {
                span.len()
            } else {
                start + piece_len(&span[start..], pre)
            };
            emit(&span[start..end])?;
            start = end;
        }
    }
    Ok(())
}
// Preserve earlier pre-tokenizer boundaries when applying the next expression.
fn isolate(
    chars: &[char],
    cuts: &mut Vec<usize>,
    matches: impl Fn(char) -> bool,
    space: bool,
    single: bool,
) {
    let mut extra = vec![];
    for w in cuts.windows(2) {
        let mut i = w[0];
        let end = w[1];
        while i < end {
            let start = i;
            if space && flags(chars[i]) & 256 != 0 && i + 1 < end && matches(chars[i + 1]) {
                i += 1
            }
            if !matches(chars[i]) {
                i += 1;
                continue;
            }
            i += 1;
            while !single && i < end && matches(chars[i]) {
                i += 1
            }
            extra.extend([start, i])
        }
    }
    cuts.extend(extra);
    cuts.sort_unstable();
    cuts.dedup()
}
// mirrors: src/unicode.cpp::unicode_regex_split_custom_gpt2 and llama3
fn piece_len(s: &[char], pre: &[u8]) -> usize {
    if pre == b"raon" {
        return pat::spaced(s, true);
    }
    if pre == b"k2-horizon" && s.starts_with(&['\'', 'ſ']) {
        return 2;
    }

    if matches!(
        pre,
        b"deepseek-v3" | b"hy_v4" | b"joyai-llm" | b"hunyuan-dense" | b"spark2_5" | b"afmoe"
    ) {
        return pat::deep(s, pre == b"spark2_5");
    }
    if matches!(
        pre,
        b"youtu" | b"tiny_aya" | b"cohere2moe" | b"tekken" | b"pixtral" | b"flint" | b"gpt-4o"
    ) {
        return case_piece(s, pre);
    }
    let modern = matches!(
        pre,
        b"exaone-moe"
            | b"stablelm2"
            | b"seed-coder"
            | b"ufakzeka"
            | b"bilge"
            | b"laguna"
            | b"minicpm5"
            | b"k2-horizon"
            | b"llama-bpe"
            | b"qwen2"
            | b"qwen35"
    );
    let mark = matches!(pre, b"qwen35" | b"k2-horizon");
    let c = s[0];
    if c == '\'' && !matches!(pre, b"ufakzeka" | b"bilge") {
        for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
            if s.len() > suffix.len()
                && suffix
                    .chars()
                    .zip(&s[1..])
                    .all(|(a, &b)| a == if modern { b.to_ascii_lowercase() } else { b })
            {
                return 1 + suffix.len();
            }
        }
    }
    if pre == b"exaone-moe" {
        return pat::spaced(s, false);
    }
    let class = |i: usize| {
        s.get(i).map(|&ch| {
            let f = flags(ch);
            if f & 256 != 0 {
                256
            } else if f & 4 != 0
                || (pre == b"k2-horizon" && matches!(ch, '\u{200c}' | '\u{200d}'))
                || (mark && f & 16 != 0)
            {
                4
            } else {
                f & 2
            }
        })
    };
    let nl = |i: usize| matches!(s.get(i), Some('\n' | '\r'));
    if modern && !nl(0) && class(0) != Some(2) && (class(0) == Some(4) || class(1) == Some(4)) {
        let mut i = 1;
        while class(i) == Some(4) {
            i += 1
        }
        return i;
    }
    if modern && class(0) == Some(2) {
        let mut i = 1;
        while matches!(pre, b"llama-bpe" | b"bilge" | b"minicpm5" | b"k2-horizon")
            && i < 3
            && class(i) == Some(2)
        {
            i += 1
        }
        return i;
    }
    if pre == b"k2-horizon" {
        let start = usize::from(c == ' ');
        let n = pat::run(&s[start..], |x| flags(x) & (256 | 4 | 2) == 0);
        if n > 0 {
            return start + n + pat::run(&s[start + n..], pat::nl);
        }
    }
    let skip = usize::from(c == ' ' && s.len() > 1);
    let group = class(skip);
    if group == Some(256) || (modern && group != Some(0)) {
        let (mut i, mut last) = (0, 0);
        while class(i) == Some(256) {
            if nl(i) {
                last = i + 1
            }
            i += 1
        }
        if modern && last > 0 {
            return last;
        }
        return if i > 1 && i < s.len() {
            i - 1
        } else {
            i.max(1)
        };
    }
    let mut i = skip + 1;
    while class(i) == group {
        i += 1
    }
    if modern && pre != b"seed-coder" {
        while nl(i) {
            i += 1
        }
    }
    if matches!(pre, b"falcon" | b"" | b"default") && group == Some(2) {
        if skip == 1 && pre != b"falcon" {
            return 1;
        }
        if s[skip..i].iter().all(char::is_ascii_digit) && i - skip >= 3 {
            return if skip == 1 { 1 } else { 3 };
        }
    }
    i
}

// mirrors: src/llama-vocab.cpp::llama_vocab_get_bpe_pre (GPT4O, TEKKEN, FLINT)
fn case_piece(s: &[char], pre: &[u8]) -> usize {
    let tekken = matches!(pre, b"tekken" | b"pixtral");
    let flint = pre == b"flint";
    let unicode_case = flint || matches!(pre, b"youtu" | b"tiny_aya" | b"cohere2moe");
    let c = s[0];
    if flags(c) & 2 != 0 {
        return s
            .iter()
            .take(if tekken || pre == b"youtu" { 1 } else { 3 })
            .take_while(|&&ch| flags(ch) & 2 != 0)
            .count();
    }
    let mut i = usize::from(!matches!(c, '\n' | '\r') && flags(c) & 6 == 0);
    let letter = |c: char| flags(c) & (4 | 16) != 0;
    if !s.get(i).is_some_and(|&ch| letter(ch)) {
        i = 0
    }
    let start = i;
    let upper = |c: char| {
        letter(c)
            && if unicode_case {
                flags(c) & 512 == 0
            } else {
                !c.is_ascii_lowercase()
            }
    };
    let lower = |c: char| {
        letter(c)
            && if unicode_case {
                flags(c) & 1024 == 0
            } else {
                !c.is_ascii_uppercase()
            }
    };
    let mut last_lower = None;
    while i < s.len() && upper(s[i]) {
        if lower(s[i]) {
            last_lower = Some(i + 1)
        }
        i += 1
    }
    if i < s.len() && lower(s[i]) {
        while i < s.len() && lower(s[i]) {
            i += 1
        }
    } else if let Some(end) = last_lower {
        i = end
    }
    if start == 1 && letter(c) && last_lower.is_none() && !s[start..i].iter().any(|&x| lower(x)) {
        i = 1
    }
    if i > 0 {
        if !tekken && s.get(i) == Some(&'\'') {
            for suffix in ["s", "t", "re", "ve", "m", "ll", "d"] {
                if s.len() - i > suffix.len()
                    && suffix
                        .chars()
                        .zip(&s[i + 1..])
                        .all(|(a, b)| a == b.to_ascii_lowercase())
                {
                    return i + 1 + suffix.len();
                }
            }
        }
        return i;
    }
    let symbol = |c: char| {
        if flint {
            flags(c) & (32 | 64) != 0
        } else {
            flags(c) & (256 | 4 | 2) == 0
        }
    };
    i = usize::from(c == ' ' && s.get(1).is_some_and(|&ch| symbol(ch)));
    while i < s.len() && symbol(s[i]) {
        i += 1
    }
    if i > 0 {
        while i < s.len() && (matches!(s[i], '\n' | '\r') || (!flint && s[i] == '/')) {
            i += 1
        }
        return i;
    }
    if flint {
        let spaces = s.iter().take_while(|&&ch| flags(ch) & 256 != 0).count();
        if let Some(pos) = s[..spaces].iter().rposition(|&x| matches!(x, '\n' | '\r')) {
            return pos + 1;
        }
        if spaces > 0 {
            return if spaces < s.len() {
                spaces.saturating_sub(1).max(1)
            } else {
                spaces
            };
        }
        // Preserve the unmatched run, leaving a possible lead for a word.
        let n = s
            .iter()
            .take_while(|&&ch| flags(ch) & (256 | 64 | 32 | 16 | 4 | 2) == 0)
            .count();
        return if s.get(n).is_some_and(|&ch| letter(ch)) {
            n.saturating_sub(1).max(1)
        } else {
            n.max(1)
        };
    }
    piece_len(s, b"qwen2")
}

#[cfg(test)]
mod tests {
    use super::*;
    fn unescape(line: &str) -> String {
        let mut input = line.chars();
        let mut text = String::new();
        while let Some(c) = input.next() {
            if c != '\\' {
                text.push(c);
                continue;
            }
            let n = match input.next().unwrap() {
                '\\' => {
                    text.push('\\');
                    continue;
                }
                'u' => 4,
                'U' => 8,
                _ => panic!(),
            };
            let hex: String = input.by_ref().take(n).collect();
            text.push(char::from_u32(u32::from_str_radix(&hex, 16).unwrap()).unwrap())
        }
        text
    }
    #[test]
    fn pre_splits() -> Result<()> {
        let dir = "../../tests/fixtures/pre";
        let inputs = std::fs::read_to_string(format!("{dir}/texts.txt"))?;
        let known = std::fs::read_to_string(format!("{dir}/known-mismatches.txt"))?;
        let mut fails = 0;
        let mut covered = BTreeSet::new();
        let mut excluded = 0;
        assert_eq!(inputs.lines().count(), 3864);
        for (id, pre, file) in [
            (8, "refact", "starcoder2-3b"),
            (9, "command-r", "starcoder2-3b"),
            (21, "smollm", "starcoder2-3b"),
            (22, "codeshell", "starcoder2-3b"),
            (25, "exaone", "starcoder2-3b"),
            (55, "mellum2", "starcoder2-3b"),
            (12, "olmo", "gpt2"),
            (19, "jais", "gpt2"),
            (31, "trillion", "gpt2"),
            (40, "granite-docling", "gpt2"),
            (14, "smaug-bpe", "meta-llama-3-8b"),
            (17, "chatglm-bpe", "meta-llama-3-8b"),
            (41, "minimax-m2", "gpt-4o"),
            (54, "granite-embed-multi-97m", "gpt-4o"),
            (32, "bailingmoe", "stablelm-2-zephyr-1_6b"),
            (36, "hunyuan", "stablelm-2-zephyr-1_6b"),
            (39, "grok-2", "stablelm-2-zephyr-1_6b"),
            (43, "solar-open", "stablelm-2-zephyr-1_6b"),
            (7, "gpt-2", "gpt2"),
            (1, "llama-bpe", "meta-llama-3-8b"),
            (10, "stablelm2", "stablelm-2-zephyr-1_6b"),
            (11, "qwen2", "stablelm-2-zephyr-1_6b"),
            (15, "poro-chat", "poro-34b-chat"),
            (18, "viking", "viking-7b"),
            (30, "superbpe", "olmo2-8b-superbpe-t180k"),
            (35, "seed-coder", "seed-coder-8b-base"),
            (59, "ufakzeka", "ufakzeka-1"),
            (20, "tekken", "mistral-nemo-base-2407"),
            (29, "gpt-4o", "gpt-4o"),
            (62, "flint", "flint"),
            (28, "deepseek-v3", "deepseek-v3"),
            (38, "hunyuan-dense", "deepseek-v3"),
            (48, "joyai-llm", "deepseek-v3"),
            (57, "hy_v4", "deepseek-v3"),
            (58, "spark2_5", "spark-x2.5-1.7b"),
            (42, "afmoe", "trinity-tokenizer"),
            (47, "tiny_aya", "north-mini-code-1.0"),
            (52, "minicpm5", "minicpm5-1b"),
            (56, "laguna", "laguna-xs.2"),
            (61, "k2-horizon", "k2-horizon-36b"),
            (26, "chameleon", "chameleon-7b"),
            (44, "youtu", "youtu-llm-2b"),
            (45, "exaone-moe", "k-exaone-236b-a23b"),
            (68, "raon", "raon-1-mini-preview"),
            (6, "starcoder", "starcoder2-3b"),
            (2, "deepseek-llm", "deepseek-llm-7b-base"),
            (3, "deepseek-coder", "deepseek-coder-6.7b-base"),
        ] {
            assert!(covered.insert(id), "duplicate pre-type {id}");
            let mut skip = BTreeSet::new();
            for line in known.lines().filter(|l| l.starts_with(&format!("{id} "))) {
                for r in line.split_once(':').unwrap().1.split_whitespace() {
                    let (a, b) = r.split_once('-').unwrap_or((r, r));
                    skip.extend(a.parse::<usize>().unwrap()..=b.parse::<usize>().unwrap());
                }
            }
            let expected = std::fs::read_to_string(format!("{dir}/{file}.txt"))?;
            assert!(
                expected
                    .lines()
                    .nth(1)
                    .unwrap()
                    .split_whitespace()
                    .skip(2)
                    .any(|s| s.parse::<usize>() == Ok(id))
            );
            assert!(skip.iter().all(|&i| i < 3864));
            excluded += skip.len();
            assert_eq!(expected.lines().count(), inputs.lines().count() + 2);
            let mut bad = 0;
            for (i, (line, target)) in inputs.lines().zip(expected.lines().skip(2)).enumerate() {
                if skip.contains(&i) {
                    continue;
                }
                let text = unescape(line);
                let mut lengths = vec![];
                split(&text, pre.as_bytes(), |p| {
                    lengths.push(p.len().to_string());
                    Ok(())
                })?;
                if lengths.join(" ") != target {
                    bad += 1;
                    if bad < 6 {
                        eprintln!("{pre} {i} {text:?} {target} {lengths:?}")
                    }
                }
            }
            eprintln!("{pre}: {bad} errors, {} excluded", skip.len());
            fails += bad;
        }
        assert_eq!((covered.len(), excluded), (47, 3615));
        assert_eq!(fails, 0);
        Ok(())
    }
}
