//! Assembly extraction — a faithful Rust port of the standalone line
//! extractor `src/extraction/asm-extractor.ts` (`.asm`, `.s`/`.S`, `.sass`,
//! and assembly `.inc` files).
//!
//! Assembly is the kernel's one grammar-less language: no single tree-sitter
//! grammar covers NASM x86-64, AMD GCN/RDNA, AArch64 GAS and NVIDIA SASS, so
//! `langs::grammar_for("asm")` is `None` and `extract_file` dispatches here
//! directly, ahead of the TypeScript/JS default. The reference is not the
//! wasm extractor (there is no asm grammar on that side either) but
//! `AsmExtractor`, and the porting contract is the other walkers': behavior
//! parity, bug-for-bug, in emission order, node ids included. Quirks kept on
//! purpose, because the parity suite pins them against the reference:
//!
//! - The file node's id is the allocator's hash of the path as its own
//!   qualified name (`addNode('file', …, filePath, 1, 0)`), not the
//!   `file:<path>` every grammar walker mints; its `visibility` is absent
//!   while every other node's is `private` unless exported/extern.
//! - A reference carries `filePath` and `language: 'asm'` (the standalone
//!   extractor sets both), written with the ref row's file-path flag and its
//!   file-language byte — no `REF_LANGUAGE_IDS` entry, so an older binary's
//!   table still verifies and simply never routes asm.
//! - Columns and end columns are JS string lengths (UTF-16 units) of the
//!   comment-stripped line, and a node's column is `code.indexOf(name)` —
//!   the FIRST occurrence in the line, which for a name that is a substring
//!   of its own directive (`%macro macro`, `extern foobar, foo`) is inside
//!   the directive or the earlier name, not at the token.
//! - `instructionOf`'s pattern is anchored with `$` and `.` does not match a
//!   line terminator, so on a CRLF file every instruction line reads as no
//!   instruction: labels still mint (data ones only by section), but no
//!   call/branch/data reference is emitted. The reference does exactly this;
//!   fixing it is a behavior change for both arms, not a porting choice.
//! - A constant's signature is `trimmed.slice(0, 200)`; a cut inside a
//!   surrogate pair stores U+FFFD (`slice_utf16_stored`), as the database
//!   stores the reference's lone half.
//!
//! Linear where the reference is not (docs/design/large-file-performance.md):
//! a label's kind looks ahead to the first deciding line, which a run of
//! alias labels or blank lines makes quadratic in the reference; here that
//! answer is precomputed for every line in one reverse pass. Label end lines
//! are one reverse pass, not a scan per label. An `extern` line naming many
//! symbols gets each name's first-occurrence column from one Aho-Corasick
//! scan of the line, not an `indexOf` per name. Every string held for a node
//! or reference is charged against the arena budget as it is made (the
//! Pascal walker's `charge_names`), so a file whose qualified names repeat a
//! very long parent label defers instead of allocating without bound; nodes
//! are held pending until the end because label/macro/struc end lines and
//! `global` exports are only known after the whole file is read.

use crate::buffers::{
    build_meta, edge_kind_index, node_kind_index, Arena, BoolFlags, EdgeRow, EmitOut, NodeRow,
    RefRow, Tables, FLAG_IS_EXPORTED, NONE, NONE_STR, REF_FLAG_FILE_PATH, REF_LANG_FILE,
};
use crate::ids;
use crate::textutil as util;
use std::collections::{HashMap, HashSet, VecDeque};

const VIS_PUBLIC: u8 = 1;
const VIS_PRIVATE: u8 = 2;

/// x86 conditional jumps (`jmp` itself and `loop*` are handled beside this).
const X86_JCC: [&str; 33] = [
    "ja", "jae", "jb", "jbe", "jc", "je", "jg", "jge", "jl", "jle", "jna", "jnae", "jnb", "jnbe",
    "jnc", "jne", "jng", "jnge", "jnl", "jnle", "jno", "jnp", "jns", "jnz", "jo", "jp", "jpe",
    "jpo", "js", "jz", "jcxz", "jecxz", "jrcxz",
];

/// Data directives whose bare-label operands are references.
const DATA_DIRECTIVES: [&str; 20] = [
    "db", "dw", "dd", "dq", "dt", "do", "dy", "dz", ".byte", ".word", ".short", ".hword",
    ".long", ".int", ".quad", ".xword", ".value", ".2byte", ".4byte", ".8byte",
];
/// Reserve directives: data context, but their operand is a size, not a label.
const RESERVE_DIRECTIVES: [&str; 13] = [
    "resb", "resw", "resd", "resq", "rest", "reso", "resy", "resz", ".space", ".skip", ".zero",
    ".comm", ".lcomm",
];

fn is_data_directive(mnemonic: &str) -> bool {
    DATA_DIRECTIVES
        .iter()
        .any(|d| mnemonic.eq_ignore_ascii_case(d))
}

fn is_reserve_directive(mnemonic: &str) -> bool {
    RESERVE_DIRECTIVES
        .iter()
        .any(|d| mnemonic.eq_ignore_ascii_case(d))
}

fn is_x86_jcc(mnemonic: &str) -> bool {
    X86_JCC.iter().any(|d| mnemonic.eq_ignore_ascii_case(d))
}

// --- JS-shaped text primitives ----------------------------------------------
// The reference's patterns are non-unicode JS regexes: `\w` is ASCII, `\s`
// is JavaScript whitespace (util::is_js_space), and the `i` flag folds ASCII
// letters only. Everything below is spelled with those classes.

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// `IDENT`'s first character: `[A-Za-z_$?]`.
fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || matches!(b, b'_' | b'$' | b'?')
}

/// `IDENT`'s later characters: `[\w$?.]`.
fn is_ident_char(b: u8) -> bool {
    is_word_byte(b) || matches!(b, b'$' | b'?' | b'.')
}

/// End of the `IDENT` starting at byte `at`, if one starts there.
fn scan_ident(s: &str, at: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if at >= bytes.len() || !is_ident_start(bytes[at]) {
        return None;
    }
    let mut end = at + 1;
    while end < bytes.len() && is_ident_char(bytes[end]) {
        end += 1;
    }
    Some(end)
}

/// End of the local label `.[A-Za-z_][\w$.]*` starting at byte `at`.
fn scan_local(s: &str, at: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if at + 1 >= bytes.len()
        || bytes[at] != b'.'
        || !(bytes[at + 1].is_ascii_alphabetic() || bytes[at + 1] == b'_')
    {
        return None;
    }
    let mut end = at + 2;
    while end < bytes.len() && (is_word_byte(bytes[end]) || matches!(bytes[end], b'$' | b'.')) {
        end += 1;
    }
    Some(end)
}

/// Whether `s` is exactly one `IDENT` (`^IDENT$`).
fn is_ident(s: &str) -> bool {
    scan_ident(s, 0) == Some(s.len())
}

/// ASCII case-insensitive prefix test (the `i` flag on a literal).
fn starts_ci(s: &str, prefix: &str) -> bool {
    s.len() >= prefix.len() && s.as_bytes()[..prefix.len()].eq_ignore_ascii_case(prefix.as_bytes())
}

/// End of `[ \t]+` at byte `at`, or `None` when there is none.
fn spaces_end(s: &str, at: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut end = at;
    while end < bytes.len() && matches!(bytes[end], b' ' | b'\t') {
        end += 1;
    }
    (end > at).then_some(end)
}

/// JS `\b` after an ASCII word character at byte `at`: the next character
/// (if any) is not an ASCII word character.
fn boundary_after(s: &str, at: usize) -> bool {
    match s[at..].chars().next() {
        None => true,
        Some(c) => !(c.is_ascii_alphanumeric() || c == '_'),
    }
}

/// A directive of the shape `prefix[ \t]+IDENT`: the name, for the first
/// prefix that matches. The reference tries its alternatives in order; the
/// prefixes of each call are disjoint at the `[ \t]+`, so order is inert.
fn directive_ident<'a>(trimmed: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    for prefix in prefixes {
        if starts_ci(trimmed, prefix) {
            if let Some(at) = spaces_end(trimmed, prefix.len()) {
                if let Some(end) = scan_ident(trimmed, at) {
                    return Some(&trimmed[at..end]);
                }
            }
        }
    }
    None
}

/// A directive of the shape `prefix[ \t]+(.+)$`: the captured rest. `.` does
/// not match a line terminator, so a rest holding one matches nothing.
fn directive_rest<'a>(trimmed: &'a str, prefixes: &[&str]) -> Option<&'a str> {
    for prefix in prefixes {
        if starts_ci(trimmed, prefix) {
            if let Some(at) = spaces_end(trimmed, prefix.len()) {
                let rest = &trimmed[at..];
                if !rest.is_empty()
                    && !rest
                        .chars()
                        .any(|c| matches!(c, '\r' | '\n' | '\u{2028}' | '\u{2029}'))
                {
                    return Some(rest);
                }
            }
        }
    }
    None
}

/// `code.indexOf(needle)` as a UTF-16 column. Every needle the reference
/// looks up stands in the line (it was read from it), so the absent case
/// never arises; it answers 0 rather than the reference's -1, which the
/// buffer's unsigned column cannot hold.
fn index_of_column(code: &str, needle: &str) -> u32 {
    match code.find(needle) {
        Some(at) => util::utf16_len(&code[..at]) as u32,
        None => 0,
    }
}

/// The first-occurrence column of each of `names` in `code`
/// (`code.indexOf(name)` per name), in one pass when there are many: an
/// `extern` line can name thousands of symbols, and an `indexOf` each reads
/// the line thousands of times. Aho-Corasick over the names; a pattern's
/// first report in end-position order is its earliest occurrence, its
/// length being fixed. Output links are unioned away as patterns are found,
/// so a name that is a suffix of many others is reported once, not per
/// position. Names are distinct (the caller dedups) and non-empty.
fn first_occurrence_columns(code: &str, names: &[String]) -> Vec<u32> {
    if names.len() <= 16 {
        return names.iter().map(|n| index_of_column(code, n)).collect();
    }
    #[derive(Default)]
    struct AcNode {
        next: HashMap<u8, usize>,
        fail: usize,
        out: Option<usize>,
        dict: usize,
    }
    let mut nodes: Vec<AcNode> = vec![AcNode::default()];
    for (pattern, name) in names.iter().enumerate() {
        let mut state = 0;
        for &b in name.as_bytes() {
            state = match nodes[state].next.get(&b) {
                Some(&next) => next,
                None => {
                    nodes.push(AcNode::default());
                    let next = nodes.len() - 1;
                    nodes[state].next.insert(b, next);
                    next
                }
            };
        }
        nodes[state].out = Some(pattern);
    }
    // Failure links, breadth-first; `dict` is the nearest failure ancestor
    // that ends a pattern (0 for none — the root ends none, names non-empty).
    let mut queue: VecDeque<usize> = VecDeque::new();
    let root_children: Vec<usize> = nodes[0].next.values().copied().collect();
    for child in root_children {
        nodes[child].fail = 0;
        nodes[child].dict = 0;
        queue.push_back(child);
    }
    while let Some(state) = queue.pop_front() {
        let transitions: Vec<(u8, usize)> =
            nodes[state].next.iter().map(|(&b, &n)| (b, n)).collect();
        for (b, child) in transitions {
            let mut fail = nodes[state].fail;
            while fail != 0 && !nodes[fail].next.contains_key(&b) {
                fail = nodes[fail].fail;
            }
            let fail = nodes[fail].next.get(&b).copied().unwrap_or(0);
            nodes[child].fail = fail;
            nodes[child].dict = if nodes[fail].out.is_some() {
                fail
            } else {
                nodes[fail].dict
            };
            queue.push_back(child);
        }
    }
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        let mut root = x;
        while parent[root] != root {
            root = parent[root];
        }
        while parent[x] != root {
            let next = parent[x];
            parent[x] = root;
            x = next;
        }
        root
    }
    let mut parent: Vec<usize> = (0..nodes.len()).collect();
    let mut found: Vec<Option<usize>> = vec![None; names.len()];
    let mut remaining = names.len();
    let mut state = 0usize;
    for (pos, &b) in code.as_bytes().iter().enumerate() {
        while state != 0 && !nodes[state].next.contains_key(&b) {
            state = nodes[state].fail;
        }
        state = nodes[state].next.get(&b).copied().unwrap_or(0);
        let mut candidate = if nodes[state].out.is_some() {
            state
        } else {
            nodes[state].dict
        };
        candidate = find(&mut parent, candidate);
        while candidate != 0 {
            let pattern = nodes[candidate].out.expect("an output node ends a pattern");
            if found[pattern].is_none() {
                found[pattern] = Some(pos + 1 - names[pattern].len());
                remaining -= 1;
            }
            let next = find(&mut parent, nodes[candidate].dict);
            parent[candidate] = next;
            candidate = next;
        }
        if remaining == 0 {
            break;
        }
    }
    // Byte offsets to UTF-16 columns: one prefix table, only when the line
    // holds a character outside ASCII (an extern list ordinarily does not).
    if code.is_ascii() {
        return found
            .iter()
            .map(|at| at.unwrap_or(0) as u32)
            .collect();
    }
    let mut units_at_byte: Vec<u32> = vec![0; code.len() + 1];
    let mut units = 0u32;
    for (at, c) in code.char_indices() {
        units_at_byte[at] = units;
        units += c.len_utf16() as u32;
    }
    units_at_byte[code.len()] = units;
    found
        .iter()
        .map(|at| units_at_byte[at.unwrap_or(0)])
        .collect()
}

// --- labels and instructions -------------------------------------------------

struct LabelMatch<'a> {
    name: &'a str,
    /// Leading spaces/tabs — the node's column (all ASCII, so bytes are units).
    column: u32,
    /// Byte offset just past the colon: the rest of the line.
    rest_at: usize,
    local: bool,
}

/// `LOCAL_LABEL_RE` / `GLOBAL_LABEL_RE` on a comment-stripped line: a local
/// label is tried first, as the reference does (the two are disjoint — a
/// global never starts with `.`).
fn label_match(code: &str) -> Option<LabelMatch<'_>> {
    let bytes = code.as_bytes();
    let mut at = 0;
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    if let Some(end) = scan_local(code, at) {
        if bytes.get(end) == Some(&b':') {
            return Some(LabelMatch {
                name: &code[at..end],
                column: at as u32,
                rest_at: end + 1,
                local: true,
            });
        }
        return None;
    }
    let end = scan_ident(code, at)?;
    if bytes.get(end) != Some(&b':') {
        return None;
    }
    Some(LabelMatch {
        name: &code[at..end],
        column: at as u32,
        rest_at: end + 1,
        local: false,
    })
}

/// The label prefix `instructionOf` strips: `^[ \t]*(?:IDENT|local|\d+):[ \t]*`.
/// The line after it, or the line itself when there is no such prefix.
fn strip_label_prefix(code: &str) -> &str {
    let bytes = code.as_bytes();
    let mut at = 0;
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    let end = scan_ident(code, at)
        .or_else(|| scan_local(code, at))
        .or_else(|| {
            let mut end = at;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            (end > at).then_some(end)
        });
    match end {
        Some(end) if bytes.get(end) == Some(&b':') => {
            let mut rest = end + 1;
            while rest < bytes.len() && matches!(bytes[rest], b' ' | b'\t') {
                rest += 1;
            }
            &code[rest..]
        }
        _ => code,
    }
}

/// The SASS predicate `instructionOf` strips: `^[ \t]*@!?U?P\d+[ \t]+` (`i`).
fn strip_predicate(code: &str) -> &str {
    let bytes = code.as_bytes();
    let mut at = 0;
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    if bytes.get(at) != Some(&b'@') {
        return code;
    }
    at += 1;
    if bytes.get(at) == Some(&b'!') {
        at += 1;
    }
    // `U?P`: the U is taken only when a P follows it (the pattern backtracks
    // the other way to the same failure, so this is the whole of it).
    if matches!(bytes.get(at).copied(), Some(b'U' | b'u'))
        && matches!(bytes.get(at + 1).copied(), Some(b'P' | b'p'))
    {
        at += 1;
    }
    if !matches!(bytes.get(at).copied(), Some(b'P' | b'p')) {
        return code;
    }
    at += 1;
    let digits = at;
    while at < bytes.len() && bytes[at].is_ascii_digit() {
        at += 1;
    }
    if at == digits {
        return code;
    }
    match spaces_end(code, at) {
        Some(rest) => &code[rest..],
        None => code,
    }
}

struct Instruction<'a> {
    mnemonic: &'a str,
    /// The operand text, trimmed as the reference trims it.
    operands: &'a str,
    /// UTF-16 column of the mnemonic in the whole line.
    column: u32,
}

/// `instructionOf`: the mnemonic and operand text of a line, after any
/// label/predicate prefix. The pattern is
/// `^([ \t]*)([A-Za-z_%.][\w$.]*)(?:[ \t]+(.*))?$`, so a line terminator
/// anywhere in what is left (a CRLF file's `\r`) matches nothing — see the
/// module doc.
fn instruction_of(code: &str) -> Option<Instruction<'_>> {
    let rest = strip_predicate(strip_label_prefix(code));
    if rest
        .chars()
        .any(|c| matches!(c, '\r' | '\n' | '\u{2028}' | '\u{2029}'))
    {
        return None;
    }
    let bytes = rest.as_bytes();
    let mut at = 0;
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    let start = at;
    if at >= bytes.len()
        || !(bytes[at].is_ascii_alphabetic() || matches!(bytes[at], b'_' | b'%' | b'.'))
    {
        return None;
    }
    at += 1;
    while at < bytes.len() && (is_word_byte(bytes[at]) || matches!(bytes[at], b'$' | b'.')) {
        at += 1;
    }
    let mnemonic = &rest[start..at];
    let operands = if at == rest.len() {
        ""
    } else {
        let after = spaces_end(rest, at)?;
        util::js_trim(&rest[after..])
    };
    // `code.length - rest.length + leading.length`, in UTF-16 units.
    let column = (util::utf16_len(code) - util::utf16_len(rest) + start) as u32;
    Some(Instruction {
        mnemonic,
        operands,
        column,
    })
}

/// `splitOperands`: operands split on top-level commas (brackets, parens and
/// strings nest; a quote ends at its own character, escapes unhandled, as
/// the reference has it). Middle empty parts are kept; a trailing empty one
/// is not.
fn split_operands(operands: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = Vec::new();
    let mut depth = 0i32;
    let mut quote: Option<char> = None;
    let mut start = 0usize;
    for (at, ch) in operands.char_indices() {
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '\'' | '"' | '`' => quote = Some(ch),
            '[' | '(' | '{' => depth += 1,
            ']' | ')' | '}' => depth = (depth - 1).max(0),
            ',' if depth == 0 => {
                parts.push(util::js_trim(&operands[start..at]));
                start = at + 1;
            }
            _ => {}
        }
    }
    let last = util::js_trim(&operands[start..]);
    if !last.is_empty() {
        parts.push(last);
    }
    parts
}

/// Whether a name is a register: the reference's set, or its `REGISTER_RE`.
fn is_register(name: &str) -> bool {
    // Every register either spelling admits is at most five characters.
    if name.len() > 5 {
        return false;
    }
    let mut lower = [0u8; 5];
    for (slot, b) in lower.iter_mut().zip(name.bytes()) {
        *slot = b.to_ascii_lowercase();
    }
    let lower = &lower[..name.len()];
    let word = std::str::from_utf8(lower).unwrap_or("");
    if matches!(
        word,
        "rax" | "rbx" | "rcx" | "rdx" | "rsi" | "rdi" | "rbp" | "rsp" | "rip" | "eax" | "ebx"
            | "ecx" | "edx" | "esi" | "edi" | "ebp" | "esp" | "ax" | "bx" | "cx" | "dx" | "si"
            | "di" | "bp" | "sp" | "al" | "ah" | "bl" | "bh" | "cl" | "ch" | "dl" | "dh" | "sil"
            | "dil" | "bpl" | "spl" | "r8" | "r9" | "r10" | "r11" | "r12" | "r13" | "r14"
            | "r15" | "r8d" | "r9d" | "r10d" | "r11d" | "r12d" | "r13d" | "r14d" | "r15d"
            | "r8w" | "r9w" | "r10w" | "r11w" | "r12w" | "r13w" | "r14w" | "r15w" | "r8b"
            | "r9b" | "r10b" | "r11b" | "r12b" | "r13b" | "r14b" | "r15b" | "cs" | "ds" | "es"
            | "fs" | "gs" | "ss" | "lr" | "pc" | "xzr" | "wzr" | "fp" | "ip" | "sl" | "sb"
            | "vcc" | "scc" | "exec" | "m0" | "rz" | "pt" | "upt"
    ) {
        return true;
    }
    // REGISTER_RE, alternative by alternative, on the lowered name. A digit
    // run is the run the pattern writes: no leading zero but the zero itself
    // where the pattern is a value (`[0-9]|[12][0-9]|30`), any run of the
    // written length elsewhere (`[0-9]{1,3}` admits `007`).
    let digits = |bytes: &[u8]| !bytes.is_empty() && bytes.iter().all(u8::is_ascii_digit);
    match lower {
        [b's', b't'] => true,
        [b's', b't', d] => (b'0'..=b'7').contains(d),
        [b'd', b'r', rest @ ..] => rest.len() <= 2 && digits(rest),
        [b'x' | b'y' | b'z', b'm', b'm', rest @ ..] => rest.len() <= 2 && digits(rest),
        [b'x' | b'w' | b'b' | b'q' | b'd' | b's', rest @ ..] if !rest.is_empty() => {
            // [xwbqds]([0-9]|[12][0-9]|30) — and [sv][0-9]{1,3} for `s`.
            let value_form = digits(rest)
                && (rest.len() == 1
                    || (rest.len() == 2
                        && (matches!(rest[0], b'1' | b'2') || matches!(rest, b"30"))));
            value_form || (lower[0] == b's' && rest.len() <= 3 && digits(rest))
        }
        [b'v', rest @ ..] => rest.len() <= 3 && digits(rest),
        [b'r', rest @ ..] => rest.len() <= 3 && digits(rest),
        [b'u', b'r', rest @ ..] => rest.len() <= 3 && digits(rest),
        [b'p', rest @ ..] => rest.len() <= 2 && digits(rest),
        [b'u', b'p', rest @ ..] => rest.len() <= 2 && digits(rest),
        [b'k', d] => (b'0'..=b'7').contains(d),
        [b'm', b'm', d] => (b'0'..=b'7').contains(d),
        [b'c', b'r', rest @ ..] => rest.len() <= 2 && digits(rest),
        _ => false,
    }
}

/// `namedTarget`: the named target of an operand, or `None` when it names no
/// label — registers, memory, `$`, numbers and computed forms mint nothing;
/// `label+8` / `foo@PLT` name their label.
fn named_target(operand: &str) -> Option<&str> {
    let mut tok = util::js_trim(operand);
    // Operand prefixes (`call qword [..]`, `jmp short .done`), each followed
    // by JS whitespace; the reference re-trims after every removal.
    loop {
        let prefix = ["near", "far", "short", "qword", "dword", "word", "byte", "ptr", "rel"]
            .iter()
            .find(|word| {
                starts_ci(tok, word)
                    && tok[word.len()..]
                        .chars()
                        .next()
                        .is_some_and(util::is_js_space)
            });
        let Some(word) = prefix else { break };
        let rest = &tok[word.len()..];
        let skipped: usize = rest
            .chars()
            .take_while(|c| util::is_js_space(*c))
            .map(char::len_utf8)
            .sum();
        tok = util::js_trim(&rest[skipped..]);
    }
    // The first space/tab-delimited token.
    let end = tok.find([' ', '\t']).unwrap_or(tok.len());
    tok = &tok[..end];
    // A relocation suffix (`foo@PLT`); `GOTPCREL` before `GOT`, as the
    // pattern's `$` anchor decides between them.
    for suffix in ["@GOTPCREL", "@PLT", "@GOT", "@TLSGD", "@TPOFF"] {
        if tok.len() > suffix.len()
            && tok.as_bytes()[tok.len() - suffix.len()..].eq_ignore_ascii_case(suffix.as_bytes())
        {
            tok = &tok[..tok.len() - suffix.len()];
            break;
        }
    }
    // A local, then a global: the name run, then nothing or a `+`/`-` tail
    // (the patterns' lazy name can only stop where the tail begins, and the
    // run's own characters are never `+`/`-`).
    if let Some(end) = scan_local(tok, 0) {
        let rest = &tok[end..];
        if rest.is_empty() || rest.starts_with(['+', '-']) {
            return Some(&tok[..end]);
        }
        return None;
    }
    let end = scan_ident(tok, 0)?;
    let rest = &tok[end..];
    if !(rest.is_empty() || rest.starts_with(['+', '-'])) {
        return None;
    }
    let name = &tok[..end];
    if is_register(name) {
        return None;
    }
    Some(name)
}

// --- comment stripping -------------------------------------------------------

/// `/^\s*%comment\b/i` (or `%endcomment`) on a raw line.
fn is_percent_comment_line(raw: &str, word: &str) -> bool {
    let skipped: usize = raw
        .chars()
        .take_while(|c| util::is_js_space(*c))
        .map(char::len_utf8)
        .sum();
    let rest = &raw[skipped..];
    starts_ci(rest, word) && boundary_after(rest, word.len())
}

/// `stripComments`: one code-only view of each line — `;` and `//` comments
/// and `/* … */` block comments (state carried across lines) removed,
/// `%comment … %endcomment` blocks blanked, string/char literals kept whole
/// so a `;` inside `db 'a;b'` starts no comment.
fn strip_comments(raw_lines: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(raw_lines.len());
    let mut in_block = false;
    let mut in_nasm_comment = false;
    for raw in raw_lines {
        if in_nasm_comment {
            if is_percent_comment_line(raw, "%endcomment") {
                in_nasm_comment = false;
            }
            out.push(String::new());
            continue;
        }
        if is_percent_comment_line(raw, "%comment") {
            in_nasm_comment = true;
            out.push(String::new());
            continue;
        }
        let mut code = String::with_capacity(raw.len());
        let mut quote: Option<char> = None;
        let mut chars = raw.chars().peekable();
        while let Some(ch) = chars.next() {
            let next = chars.peek().copied();
            if in_block {
                if ch == '*' && next == Some('/') {
                    in_block = false;
                    chars.next();
                }
                continue;
            }
            if let Some(q) = quote {
                code.push(ch);
                if ch == '\\' && q != '\'' && next.is_some() {
                    code.push(next.expect("checked above"));
                    chars.next();
                } else if ch == q {
                    quote = None;
                }
                continue;
            }
            match ch {
                '\'' | '"' | '`' => {
                    quote = Some(ch);
                    code.push(ch);
                }
                '/' if next == Some('*') => {
                    in_block = true;
                    chars.next();
                }
                ';' => break,
                '/' if next == Some('/') => break,
                _ => code.push(ch),
            }
        }
        out.push(code);
    }
    out
}

// --- sections and lists ------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Section {
    Code,
    Data,
    Unknown,
}

/// The section a trimmed line opens, if it is a section directive:
/// `section|segment NAME`, `.section NAME`, or a bare `.text`/`.data`/…
fn section_of(trimmed: &str) -> Option<Section> {
    let name: &str = 'name: {
        for prefix in ["section", "segment", ".section"] {
            if starts_ci(trimmed, prefix) {
                if let Some(at) = spaces_end(trimmed, prefix.len()) {
                    let bytes = trimmed.as_bytes();
                    let mut end = at;
                    while end < bytes.len()
                        && (is_word_byte(bytes[end]) || matches!(bytes[end], b'.' | b'$'))
                    {
                        end += 1;
                    }
                    if end > at {
                        break 'name &trimmed[at..end];
                    }
                }
            }
        }
        for bare in [".text", ".data", ".bss", ".rodata", ".rdata"] {
            if starts_ci(trimmed, bare) && boundary_after(trimmed, bare.len()) {
                break 'name &trimmed[..bare.len()];
            }
        }
        return None;
    };
    let name = name.to_ascii_lowercase();
    // /(?:^|\.)(?:text|code|init|boot)/ or the name holds `text` anywhere.
    let code_word = ["text", "code", "init", "boot"]
        .iter()
        .any(|word| name.split('.').any(|segment| segment.starts_with(word)));
    if code_word || name.contains("text") {
        Some(Section::Code)
    } else if ["data", "bss", "rodata", "rdata", "note", "comment"]
        .iter()
        .any(|word| name.contains(word))
    {
        Some(Section::Data)
    } else {
        Some(Section::Unknown)
    }
}

/// `rest.split(/[,\s]+/)`: the parts of a `global`/`extern` list, empty
/// end parts included, as JS `split` gives them.
fn split_list(rest: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut at = 0usize;
    let bytes = rest.as_bytes();
    while at < rest.len() {
        let ch_len = rest[at..].chars().next().map_or(1, char::len_utf8);
        let ch = rest[at..].chars().next().unwrap_or('\0');
        if bytes[at] == b',' || util::is_js_space(ch) {
            parts.push(&rest[start..at]);
            // The whole separator run is one split point.
            at += ch_len;
            while at < rest.len() {
                let next = rest[at..].chars().next().unwrap_or('\0');
                if bytes[at] == b',' || util::is_js_space(next) {
                    at += next.len_utf8();
                } else {
                    break;
                }
            }
            start = at;
        } else {
            at += ch_len;
        }
    }
    parts.push(&rest[start..]);
    parts
}

// --- the walker --------------------------------------------------------------

/// A node held until the file is read whole: a label's end line, a macro's
/// and a struc's end line, and a `global` export are settled afterwards.
struct PendingNode {
    kind: &'static str,
    name: String,
    qualified_name: String,
    id: String,
    start_line: u32,
    end_line: u32,
    start_column: u32,
    end_column: u32,
    visibility: u8,
    is_exported: Option<bool>,
    signature: Option<String>,
    macro_decorator: bool,
}

struct NodeSpec {
    kind: &'static str,
    name: String,
    qualified_name: String,
    line: u32,
    column: u32,
    end_column: u32,
    visibility: u8,
    signature: Option<String>,
    macro_decorator: bool,
}

/// Where a reference is attributed from, and what qualifies a local target.
#[derive(Clone, Copy)]
struct RefSite<'a> {
    from: u32,
    /// The enclosing global's name, or the file stem when there is none.
    parent: &'a str,
    line: u32,
    column: u32,
}

struct Walker<'a> {
    file_path: &'a str,
    nodes: Vec<PendingNode>,
    tables: Tables,
    arena: Arena,
    ids: ids::NodeIdAllocator,
    /// Bytes of node/reference strings made so far, against the arena budget
    /// (see the module doc): past it the file defers to the reference.
    charged: usize,
    budget: usize,
    over_budget: bool,
}

impl<'a> Walker<'a> {
    fn charge(&mut self, bytes: usize) {
        if self.over_budget {
            return;
        }
        self.charged = self.charged.saturating_add(bytes);
        if self.charged > self.budget {
            self.over_budget = true;
            crate::stack::pass_arena_budget();
        }
    }

    /// `addNode`: the id is the allocator's, over the qualified name.
    fn add_node(&mut self, spec: NodeSpec) -> u32 {
        let id = self.ids.generate(
            self.file_path,
            spec.kind,
            &spec.qualified_name,
            spec.line,
            spec.column,
        );
        self.charge(
            spec.name.len()
                + spec.qualified_name.len()
                + id.len()
                + spec.signature.as_ref().map_or(0, String::len)
                + if spec.macro_decorator { "macro".len() } else { 0 },
        );
        let row = self.nodes.len() as u32;
        self.nodes.push(PendingNode {
            kind: spec.kind,
            name: spec.name,
            qualified_name: spec.qualified_name,
            id,
            start_line: spec.line,
            end_line: spec.line,
            start_column: spec.column,
            end_column: spec.end_column,
            visibility: spec.visibility,
            is_exported: None,
            signature: spec.signature,
            macro_decorator: spec.macro_decorator,
        });
        row
    }

    fn contains(&mut self, parent: u32, child: u32) {
        self.tables.push_edge(&EdgeRow {
            source_idx: parent,
            target_idx: child,
            kind: edge_kind_index("contains").expect("contains is an edge kind"),
            provenance: 0,
            line: NONE,
            column: NONE,
            metadata_json: NONE_STR,
            source_id_str: NONE_STR,
            target_id_str: NONE_STR,
        });
    }

    /// `addRef`: every asm reference carries the file's path and language.
    fn add_ref(&mut self, from: u32, name: String, kind: &str, line: u32, column: u32) {
        let name_ref = self.arena.put(&name);
        self.tables.push_ref_full(
            &RefRow {
                from_idx: from,
                kind: edge_kind_index(kind).expect("a reference kind is an edge kind"),
                line,
                column,
                reference_name: name_ref,
                candidates: NONE_STR,
                from_id_str: NONE_STR,
            },
            REF_FLAG_FILE_PATH,
            REF_LANG_FILE,
        );
    }

    /// A call/branch/data operand naming a label becomes a reference, a
    /// local target qualified by its parent so `.done` never resolves
    /// across functions by bare name. Charged before the qualified name is
    /// built, so a very long parent repeated per reference defers early.
    fn ref_operand(&mut self, operand: Option<&str>, kind: &str, site: RefSite<'_>) {
        let Some(target) = operand.and_then(named_target) else {
            return;
        };
        let name_len = if let Some(local) = target.strip_prefix('.') {
            site.parent.len() + 1 + local.len()
        } else {
            target.len()
        };
        self.charge(name_len);
        if self.over_budget {
            return;
        }
        let name = if let Some(local) = target.strip_prefix('.') {
            format!("{}.{local}", site.parent)
        } else {
            target.to_string()
        };
        self.add_ref(site.from, name, kind, site.line, site.column);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LabelKind {
    Function,
    Variable,
}

impl LabelKind {
    fn node_kind(self) -> &'static str {
        match self {
            LabelKind::Function => "function",
            LabelKind::Variable => "variable",
        }
    }
}

/// What one line decides for a label looking ahead to it: a data/reserve
/// directive is data, anything else (or no instruction at all) is code.
fn deciding_kind(code: &str) -> LabelKind {
    match instruction_of(code) {
        Some(insn)
            if is_data_directive(insn.mnemonic) || is_reserve_directive(insn.mnemonic) =>
        {
            LabelKind::Variable
        }
        _ => LabelKind::Function,
    }
}

/// Whether the label-kind lookahead skips a line: blank, an align/conditional
/// directive, or an alias label with nothing after it.
fn lookahead_skips(code: &str, trimmed: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }
    // /^(?:align|%ifdef|%ifndef|%if\b|%else|%endif|%rep|%endrep)/i
    if starts_ci(trimmed, "align")
        || starts_ci(trimmed, "%ifdef")
        || starts_ci(trimmed, "%ifndef")
        || (starts_ci(trimmed, "%if") && boundary_after(trimmed, 3))
        || starts_ci(trimmed, "%else")
        || starts_ci(trimmed, "%endif")
        || starts_ci(trimmed, "%rep")
        || starts_ci(trimmed, "%endrep")
    {
        return true;
    }
    match label_match(code) {
        Some(label) => util::js_trim(&code[label.rest_at..]).is_empty(),
        None => false,
    }
}

pub fn extract(file_path: &str, source: &str) -> Result<EmitOut, String> {
    let t0 = std::time::Instant::now();
    let raw_lines: Vec<&str> = source.split('\n').collect();
    let lines = strip_comments(&raw_lines);
    let trimmed: Vec<&str> = lines.iter().map(|line| util::js_trim(line)).collect();
    // The label-kind lookahead, answered for every line in one reverse pass:
    // `lookahead[i]` is what the first deciding line after `i` decides, or
    // code when there is none (the reference scans forward per label).
    let mut lookahead: Vec<LabelKind> = vec![LabelKind::Function; lines.len()];
    let mut next_deciding = LabelKind::Function;
    for i in (0..lines.len()).rev() {
        lookahead[i] = next_deciding;
        if !lookahead_skips(&lines[i], trimmed[i]) {
            next_deciding = deciding_kind(&lines[i]);
        }
    }

    let base_name = file_path.rsplit('/').next().unwrap_or(file_path);
    let file_stem = match base_name.rfind('.') {
        Some(dot) => &base_name[..dot],
        None => base_name,
    };

    let mut w = Walker {
        file_path,
        nodes: Vec::new(),
        tables: Tables::default(),
        arena: Arena::default(),
        ids: ids::NodeIdAllocator::default(),
        charged: 0,
        budget: crate::stack::arena_limit(),
        over_budget: false,
    };

    // The file node, as `addNode('file', …)` mints it (see the module doc):
    // no visibility, end line the raw line count, end column the first raw
    // line's length.
    let file_row = w.add_node(NodeSpec {
        kind: "file",
        name: if base_name.is_empty() {
            file_path.to_string()
        } else {
            base_name.to_string()
        },
        qualified_name: file_path.to_string(),
        line: 1,
        column: 0,
        end_column: util::utf16_len(raw_lines[0]) as u32,
        visibility: 0,
        signature: None,
        macro_decorator: false,
    });
    w.nodes[file_row as usize].end_line = raw_lines.len() as u32;

    let mut section = Section::Unknown;
    let mut current_global: Option<(u32, String)> = None;
    let mut macro_node: Option<u32> = None;
    let mut struc_node: Option<(u32, String)> = None;
    // (row, is global, name) per label, for end lines and exports.
    let mut labels: Vec<(u32, bool, String)> = Vec::new();
    let mut exported: HashSet<String> = HashSet::new();
    let mut extern_seen: HashSet<String> = HashSet::new();

    for i in 0..lines.len() {
        if w.over_budget {
            break;
        }
        let code = &lines[i];
        let line = trimmed[i];
        let line_num = (i + 1) as u32;
        if line.is_empty() {
            continue;
        }
        let end_column = util::utf16_len(code) as u32;

        // --- section tracking ---
        if let Some(opened) = section_of(line) {
            section = opened;
            continue;
        }

        // --- include ---
        if let Some(path) = include_path(line) {
            let row = w.add_node(NodeSpec {
                kind: "import",
                name: path.to_string(),
                qualified_name: path.to_string(),
                line: line_num,
                column: index_of_column(code, line),
                end_column,
                visibility: VIS_PRIVATE,
                signature: Some(line.to_string()),
                macro_decorator: false,
            });
            w.contains(file_row, row);
            w.charge(path.len());
            if !w.over_budget {
                w.add_ref(
                    file_row,
                    path.to_string(),
                    "imports",
                    line_num,
                    index_of_column(code, path),
                );
            }
            continue;
        }

        // --- macro definition ---
        if let Some(name) = directive_ident(line, &["%macro", "%imacro", ".macro"]) {
            let row = w.add_node(NodeSpec {
                kind: "constant",
                name: name.to_string(),
                qualified_name: name.to_string(),
                line: line_num,
                column: index_of_column(code, name),
                end_column,
                visibility: VIS_PRIVATE,
                signature: Some(line.to_string()),
                macro_decorator: true,
            });
            w.contains(file_row, row);
            macro_node = Some(row);
            continue;
        }
        if is_directive_word(line, &["%endmacro", "%endm", ".endm"]) {
            if let Some(row) = macro_node.take() {
                w.nodes[row as usize].end_line = line_num;
            }
            continue;
        }

        // --- struc ---
        if macro_node.is_none() {
            if let Some(name) = directive_ident(line, &["struc", "%struc"]) {
                let row = w.add_node(NodeSpec {
                    kind: "struct",
                    name: name.to_string(),
                    qualified_name: name.to_string(),
                    line: line_num,
                    column: index_of_column(code, name),
                    end_column,
                    visibility: VIS_PRIVATE,
                    signature: Some(line.to_string()),
                    macro_decorator: false,
                });
                w.contains(file_row, row);
                struc_node = Some((row, name.to_string()));
                continue;
            }
        }
        if is_directive_word(line, &["endstruc", "%endstruc"]) {
            if let Some((row, _)) = struc_node.take() {
                w.nodes[row as usize].end_line = line_num;
            }
            continue;
        }

        // --- constants ---
        if let Some((name, is_macro)) = percent_define(line) {
            let row = w.add_node(NodeSpec {
                kind: "constant",
                name: name.to_string(),
                qualified_name: name.to_string(),
                line: line_num,
                column: index_of_column(code, name),
                end_column,
                visibility: VIS_PRIVATE,
                signature: Some(util::slice_utf16_stored(line, 200)),
                macro_decorator: is_macro,
            });
            w.contains(file_row, row);
            continue;
        }
        if let Some(name) = directive_ident(line, &[".equ", ".set"]) {
            let row = w.add_node(NodeSpec {
                kind: "constant",
                name: name.to_string(),
                qualified_name: name.to_string(),
                line: line_num,
                column: index_of_column(code, name),
                end_column,
                visibility: VIS_PRIVATE,
                signature: Some(util::slice_utf16_stored(line, 200)),
                macro_decorator: false,
            });
            w.contains(file_row, row);
            continue;
        }
        if struc_node.is_none() {
            if let Some(name) = equ_constant(line) {
                let row = w.add_node(NodeSpec {
                    kind: "constant",
                    name: name.to_string(),
                    qualified_name: name.to_string(),
                    line: line_num,
                    column: index_of_column(code, name),
                    end_column,
                    visibility: VIS_PRIVATE,
                    signature: Some(util::slice_utf16_stored(line, 200)),
                    macro_decorator: false,
                });
                w.contains(file_row, row);
                continue;
            }
        }

        // --- global / extern ---
        if let Some(rest) = directive_rest(line, &["global", ".globl", ".global"]) {
            for part in split_list(rest) {
                // NASM `global foo:function` names `foo`.
                let name = part.split_once(':').map_or(part, |(name, _)| name);
                if is_ident(name) {
                    exported.insert(name.to_string());
                }
            }
            continue;
        }
        if let Some(rest) = directive_rest(line, &["extern", ".extern"]) {
            let mut names: Vec<String> = Vec::new();
            for part in split_list(rest) {
                let name = part.split_once(':').map_or(part, |(name, _)| name);
                if is_ident(name) && extern_seen.insert(name.to_string()) {
                    names.push(name.to_string());
                }
            }
            let columns = first_occurrence_columns(code, &names);
            for (name, column) in names.into_iter().zip(columns) {
                if w.over_budget {
                    break;
                }
                let row = w.add_node(NodeSpec {
                    kind: "import",
                    qualified_name: name.clone(),
                    signature: Some(format!("extern {name}")),
                    name,
                    line: line_num,
                    column,
                    end_column,
                    visibility: VIS_PUBLIC,
                    macro_decorator: false,
                });
                w.contains(file_row, row);
            }
            continue;
        }

        // --- labels ---
        // A `%%local` macro label mints nothing (its name is expansion-local);
        // the line still falls through to the instruction read, as the
        // reference has it (which then reads no instruction from it).
        let percent_local = {
            let bytes = code.as_bytes();
            let mut at = 0;
            while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
                at += 1;
            }
            bytes[at..].starts_with(b"%%")
        };
        if !percent_local {
            if let Some(label) = label_match(code) {
                let rest = &code[label.rest_at..];
                if label.local {
                    if let Some((struc_row, struc_name)) = &struc_node {
                        let field = &label.name[1..];
                        let row = w.add_node(NodeSpec {
                            kind: "field",
                            name: field.to_string(),
                            qualified_name: format!("{struc_name}.{field}"),
                            line: line_num,
                            column: label.column,
                            end_column,
                            visibility: VIS_PRIVATE,
                            signature: Some(line.to_string()),
                            macro_decorator: false,
                        });
                        w.contains(*struc_row, row);
                    } else {
                        let kind = label_kind(section, rest, lookahead[i]);
                        let parent_name = current_global
                            .as_ref()
                            .map_or(file_stem, |(_, name)| name.as_str());
                        let row = w.add_node(NodeSpec {
                            kind: kind.node_kind(),
                            name: label.name.to_string(),
                            qualified_name: format!("{parent_name}.{}", &label.name[1..]),
                            line: line_num,
                            column: label.column,
                            end_column,
                            visibility: VIS_PRIVATE,
                            signature: Some(line.to_string()),
                            macro_decorator: false,
                        });
                        let parent = current_global.as_ref().map_or(file_row, |(row, _)| *row);
                        w.contains(parent, row);
                        labels.push((row, false, label.name.to_string()));
                    }
                } else {
                    let kind = label_kind(section, rest, lookahead[i]);
                    let row = w.add_node(NodeSpec {
                        kind: kind.node_kind(),
                        name: label.name.to_string(),
                        qualified_name: label.name.to_string(),
                        line: line_num,
                        column: label.column,
                        end_column,
                        visibility: VIS_PRIVATE,
                        signature: Some(line.to_string()),
                        macro_decorator: false,
                    });
                    w.contains(file_row, row);
                    labels.push((row, true, label.name.to_string()));
                    current_global = Some((row, label.name.to_string()));
                }
                if util::js_trim(rest).is_empty() {
                    continue;
                }
                // else: an instruction shares the line; read it below.
            } else if numeric_label_rest(code).is_some_and(|rest| util::js_trim(rest).is_empty())
            {
                continue;
            }
        }

        // --- instruction / directive ---
        let Some(insn) = instruction_of(code) else {
            continue;
        };
        let mn = insn.mnemonic;
        let operands = split_operands(insn.operands);
        let site = RefSite {
            from: macro_node
                .or_else(|| current_global.as_ref().map(|(row, _)| *row))
                .unwrap_or(file_row),
            parent: current_global
                .as_ref()
                .map_or(file_stem, |(_, name)| name.as_str()),
            line: line_num,
            column: insn.column,
        };
        if mn == "S_CBRANCH" {
            // The generated-kernel macro form, checked before the
            // `s_cbranch*` shape, which would take the opcode as target.
            w.ref_operand(operands.get(1).copied(), "references", site);
        } else if ["call", "callq", "lcall", "bl", "blx"]
            .iter()
            .any(|word| mn.eq_ignore_ascii_case(word))
        {
            w.ref_operand(operands.first().copied(), "calls", site);
        } else if mn.eq_ignore_ascii_case("jmp")
            || mn.eq_ignore_ascii_case("jmpq")
            || is_x86_jcc(mn)
            || is_loop(mn)
            || is_gcn_branch(mn)
            || mn == "S_BRA"
            || mn.eq_ignore_ascii_case("bra")
            || starts_ci(mn, "bra.")
        {
            w.ref_operand(operands.first().copied(), "references", site);
        } else if is_aarch64_branch(mn) && operands.len() == 1 {
            w.ref_operand(operands.first().copied(), "references", site);
        } else if ["cbz", "cbnz", "tbz", "tbnz"]
            .iter()
            .any(|word| mn.eq_ignore_ascii_case(word))
        {
            w.ref_operand(operands.last().copied(), "references", site);
        } else if is_data_directive(mn) {
            for operand in operands {
                if w.over_budget {
                    break;
                }
                w.ref_operand(Some(operand), "references", site);
            }
        }
        // Everything else is opaque: no node, no reference.
    }

    if w.over_budget {
        return Err("defer: asm extraction passed the arena budget".to_string());
    }

    // Label end lines: a global runs to the next global, a local to the next
    // label of either kind (or EOF) — one reverse pass.
    let total_lines = raw_lines.len() as u32;
    let mut next_global: Option<u32> = None;
    let mut next_any: Option<u32> = None;
    for (row, global, _) in labels.iter().rev() {
        let node = &mut w.nodes[*row as usize];
        let end = if *global { next_global } else { next_any };
        node.end_line = match end {
            Some(start) => node.start_line.max(start - 1),
            None => total_lines,
        };
        next_any = Some(node.start_line);
        if *global {
            next_global = Some(node.start_line);
        }
    }
    // `global` order is free: exports apply after the whole file.
    for (row, _, name) in &labels {
        if exported.contains(name) {
            let node = &mut w.nodes[*row as usize];
            node.is_exported = Some(true);
            node.visibility = VIS_PUBLIC;
        }
    }

    // Emit the pending nodes in creation order; edges and references already
    // name their rows.
    for node in &w.nodes {
        let name = w.arena.put(&node.name);
        let qualified = w.arena.put(&node.qualified_name);
        let id = w.arena.put(&node.id);
        let signature = match &node.signature {
            Some(signature) => w.arena.put(signature),
            None => NONE_STR,
        };
        let decorators = if node.macro_decorator {
            w.arena.put("macro")
        } else {
            NONE_STR
        };
        let mut flags = BoolFlags::default();
        if let Some(is_exported) = node.is_exported {
            flags.set(FLAG_IS_EXPORTED, is_exported);
        }
        w.tables.push_node(&NodeRow {
            kind: node_kind_index(node.kind).expect("an asm node kind is a node kind"),
            visibility: node.visibility,
            flags,
            start_line: node.start_line,
            end_line: node.end_line,
            start_column: node.start_column,
            end_column: node.end_column,
            name,
            qualified_name: qualified,
            id,
            docstring: NONE_STR,
            signature,
            decorators,
            type_parameters: NONE_STR,
            return_type: NONE_STR,
            extra_json: NONE_STR,
        });
    }

    let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let meta = build_meta(&w.tables, w.arena.len(), NONE_STR, duration_ms);
    Ok(EmitOut {
        meta,
        nodes: w.tables.nodes,
        edges: w.tables.edges,
        refs: w.tables.refs,
        arena: w.arena.into_vec(),
    })
}

/// `labelKind`: the section, a data directive right under the label, or the
/// first deciding line after it (`lookahead`, precomputed).
fn label_kind(section: Section, same_line_rest: &str, lookahead: LabelKind) -> LabelKind {
    let first = instruction_of(same_line_rest);
    if let Some(insn) = &first {
        if is_data_directive(insn.mnemonic) || is_reserve_directive(insn.mnemonic) {
            return LabelKind::Variable;
        }
    }
    if section == Section::Data {
        return LabelKind::Variable;
    }
    if section == Section::Code && first.is_some() {
        return LabelKind::Function;
    }
    lookahead
}

/// `%include "path"` / `.include "path"`: the path.
fn include_path(trimmed: &str) -> Option<&str> {
    for prefix in ["%include", ".include"] {
        if starts_ci(trimmed, prefix) {
            if let Some(at) = spaces_end(trimmed, prefix.len()) {
                let rest = &trimmed[at..];
                let mut chars = rest.char_indices();
                if let Some((_, quote @ ('"' | '\''))) = chars.next() {
                    // [^"']+ then either quote.
                    let mut end = None;
                    for (offset, ch) in chars {
                        if ch == '"' || ch == '\'' {
                            end = Some(offset);
                            break;
                        }
                    }
                    if let Some(end) = end {
                        if end > quote.len_utf8() {
                            return Some(&rest[quote.len_utf8()..end]);
                        }
                    }
                }
            }
        }
    }
    None
}

/// A bare directive word with a word boundary (`%endmacro`, `.endm`, …).
fn is_directive_word(trimmed: &str, words: &[&str]) -> bool {
    words
        .iter()
        .any(|word| starts_ci(trimmed, word) && boundary_after(trimmed, word.len()))
}

/// `%define`/`%assign`/`%xdefine`/`%idefine`/`%defstr NAME` with an optional
/// immediately-attached `(params)`: the name, and whether it is function-like.
fn percent_define(trimmed: &str) -> Option<(&str, bool)> {
    for prefix in ["%define", "%assign", "%xdefine", "%idefine", "%defstr"] {
        if starts_ci(trimmed, prefix) {
            if let Some(at) = spaces_end(trimmed, prefix.len()) {
                if let Some(end) = scan_ident(trimmed, at) {
                    let rest = &trimmed[end..];
                    let is_macro = rest.starts_with('(') && rest.contains(')');
                    return Some((&trimmed[at..end], is_macro));
                }
            }
        }
    }
    None
}

/// `NAME equ …`: the name.
fn equ_constant(trimmed: &str) -> Option<&str> {
    let end = scan_ident(trimmed, 0)?;
    let at = spaces_end(trimmed, end)?;
    if starts_ci(&trimmed[at..], "equ") && boundary_after(trimmed, at + 3) {
        Some(&trimmed[..end])
    } else {
        None
    }
}

/// The rest after a numeric local label (`1:`), if the line opens with one.
fn numeric_label_rest(code: &str) -> Option<&str> {
    let bytes = code.as_bytes();
    let mut at = 0;
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    let digits = at;
    while at < bytes.len() && bytes[at].is_ascii_digit() {
        at += 1;
    }
    if at > digits && bytes.get(at) == Some(&b':') {
        Some(&code[at + 1..])
    } else {
        None
    }
}

/// `/^loop(?:e|ne|z|nz)?$/i`.
fn is_loop(mnemonic: &str) -> bool {
    ["loop", "loope", "loopne", "loopz", "loopnz"]
        .iter()
        .any(|word| mnemonic.eq_ignore_ascii_case(word))
}

/// `/^s_(?:branch|cbranch\w*)$/i`.
fn is_gcn_branch(mnemonic: &str) -> bool {
    if mnemonic.eq_ignore_ascii_case("s_branch") {
        return true;
    }
    mnemonic.len() >= "s_cbranch".len()
        && starts_ci(mnemonic, "s_cbranch")
        && mnemonic["s_cbranch".len()..].bytes().all(is_word_byte)
}

/// `/^b(?:\.[a-z]+)?$/i` — AArch64 `b` / `b.cond`.
fn is_aarch64_branch(mnemonic: &str) -> bool {
    if mnemonic.eq_ignore_ascii_case("b") {
        return true;
    }
    mnemonic.len() > 2
        && starts_ci(mnemonic, "b.")
        && mnemonic[2..].bytes().all(|b| b.is_ascii_alphabetic())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffers::NODE_ROW_SIZE;

    fn counts(out: &EmitOut) -> (u32, u32, u32) {
        let read = |at: usize| u32::from_le_bytes(out.meta[at..at + 4].try_into().unwrap());
        (read(4), read(8), read(12))
    }

    #[test]
    fn instruction_of_matches_the_reference_pattern() {
        let insn = instruction_of("  call write_cstr").unwrap();
        assert_eq!(insn.mnemonic, "call");
        assert_eq!(insn.operands, "write_cstr");
        assert_eq!(insn.column, 2);
        // A label prefix and a SASS predicate precede the mnemonic.
        assert_eq!(instruction_of("end_a: BRA end_a").unwrap().mnemonic, "BRA");
        assert_eq!(instruction_of("    @!P2 BRA start").unwrap().operands, "start");
        // CRLF: the anchored pattern reads no instruction (module doc).
        assert!(instruction_of("    call write_cstr\r").is_none());
        assert!(instruction_of("ret\r").is_none());
        // A macro-local label line reads as no instruction either.
        assert!(instruction_of("%%local: call puts").is_none());
    }

    #[test]
    fn named_target_reads_labels_not_registers() {
        assert_eq!(named_target("write_cstr"), Some("write_cstr"));
        assert_eq!(named_target(".done"), Some(".done"));
        assert_eq!(named_target("short .done"), Some(".done"));
        assert_eq!(named_target("foo@PLT"), Some("foo"));
        assert_eq!(named_target("foo+8"), Some("foo"));
        assert_eq!(named_target("rax"), None);
        assert_eq!(named_target("x30"), None);
        assert_eq!(named_target("st0"), None);
        assert_eq!(named_target("dr7"), None);
        assert_eq!(named_target("xmm15"), None);
        assert_eq!(named_target("ymm0"), None);
        assert_eq!(named_target("zmm31"), None);
        assert_eq!(named_target("[rel msg]"), None);
        assert_eq!(named_target("qword [rel msg]"), None);
        assert_eq!(named_target("$"), None);
        assert_eq!(named_target("1b"), None);
    }

    #[test]
    fn first_occurrence_columns_find_the_first_not_the_token() {
        let names: Vec<String> = (0..20).map(|i| format!("sym{i}")).collect();
        let mut names = names;
        names.push("sym".to_string());
        let code = format!("extern {}, sym", names[..20].join(", "));
        let columns = first_occurrence_columns(&code, &names);
        assert_eq!(columns[0], 7);
        // `sym` first stands inside `sym0`, not at its own token.
        assert_eq!(columns[20], 7);
        // Suffix patterns are each reported at their earliest occurrence.
        let suffixes: Vec<String> = ["a", "aa", "aaa"].iter().map(|s| s.to_string()).collect();
        let many: Vec<String> = suffixes
            .iter()
            .cloned()
            .chain((0..20).map(|i| format!("zz{i}")))
            .collect();
        assert_eq!(first_occurrence_columns("aaaa", &many)[..3], [0, 0, 0]);
    }

    #[test]
    fn extract_mints_the_nasm_shapes() {
        let source = "%include \"constants.inc\"\n%define STACK_SIZE 0x1000\nsection .text\nglobal _start\nextern puts\n_start:\n    call write_cstr\n    jmp .done\n.done:\n    call puts\n    ret\nwrite_cstr:\n    ret\nsection .rodata\nmsg:\n    db \"hi\", 0\n    dq write_cstr\n";
        let out = extract("boot.asm", source).unwrap();
        // file, include, constant, extern, _start, .done, write_cstr, msg.
        assert_eq!(counts(&out), (8, 7, 5));
        let arena = String::from_utf8_lossy(&out.arena);
        assert!(arena.contains("_start.done"), "{arena}");
        assert!(arena.contains("constants.inc"), "{arena}");
    }

    #[test]
    fn alias_labels_look_ahead_to_the_deciding_line() {
        // A chain of bare alias labels over a data directive: all variables,
        // and the lookahead is one reverse pass, not a scan per label.
        let mut source = String::new();
        for i in 0..2000 {
            source.push_str(&format!("alias{i}:\n"));
        }
        source.push_str("    db 0\n");
        let out = extract("aliases.asm", &source).unwrap();
        assert_eq!(counts(&out).0, 2001);
        // Every label row is a variable (kind index 11).
        for row in 1..2001usize {
            assert_eq!(out.nodes[row * NODE_ROW_SIZE], 11, "row {row}");
        }
    }
}
