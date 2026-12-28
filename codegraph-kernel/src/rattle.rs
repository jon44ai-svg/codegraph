//! Rattle-language extraction — a faithful port of `TreeSitterExtractor`'s
//! rattle paths (src/extraction/tree-sitter.ts) plus languages/rattle.ts.
//! The grammar (vendored, grammars/rattle) extends tree-sitter-rust, so most
//! node kinds are Rust's, but parity is against the RATTLE reference, not
//! Rust's: the core paths gated `language === 'rust'` do not run for rattle
//! and are absent here — no type-annotation refs on core functions/methods
//! (TYPE_ANNOTATION_LANGUAGES), no per-leaf `use` binding refs, no
//! function-as-value capture (no FN_REF_SPECS entry), no value refs
//! (VALUE_REF_LANGS), no static-member refs (STATIC_MEMBER_LANGS), no
//! expression-macro or Rocket route-macro refs, no turbofish stripping, no
//! `self.`/receiver-chain call naming (a method call keeps `recv.method`
//! only for a bare identifier receiver, else the bare method name, and a
//! turbofish callee keeps its type arguments as written).
//!
//! Rattle's own shapes, as languages/rattle.ts reads them:
//! - Contracts are opaque: `contract_clause` / `clause_list` /
//!   `prove_expression` / `antt_block` / `ghost_use` mint no symbols and no
//!   call references when the dispatcher reaches them. (The body walker
//!   does not consult the hook, so it recurses into a `prove_expression`'s
//!   children exactly as the reference does; an `antt_block` has no named
//!   children to find.)
//! - A top-level `ghost_item` is a `variable` with a `ghost` decorator; a
//!   ghost struct field (its `type` is an `antt_block`) mints no field.
//! - `asm fn` / `safe fn` are ordinary functions whose signature keeps the
//!   modifier word; `asm` also marks the node with an `asm` decorator. A
//!   bodiless `asm fn …;` is a `function_signature_item`.
//! - `const` is kind `constant` (never the generic variable fallback, so no
//!   phantom node for a bare-identifier initializer); `static mut` is a
//!   `variable`, a plain `static` a `constant`.
//! - `mod` is a `module` node (the only class-shaped container), so its
//!   free functions are functions qualified by containment, not methods;
//!   the same for an `extern` block's declarations.
//! - Every `use` form mints one import node named by the full path as
//!   written (glob and grouped included), plus one `imports` ref.
//! - Trait supertrait bounds are `extends` refs read by collectTypeNames
//!   (a scoped bound contributes its last segment; generic arguments are
//!   named too), at the bounds node's position, deduplicated. A trait
//!   written inside a function body takes the core interface path instead
//!   (the body walker bypasses the hook): no signature or visibility, and
//!   inheritance reads `trait_bounds` the generic way.
//! - Claimed declarations (const/static/ghost, type alias, trait, field,
//!   enum variant, macro, module/extern free function) read their docstring
//!   with rattle.ts's docstringOf (only `///` / `/**` runs, stepping over
//!   attribute items); core declarations read the core preceding docstring
//!   (an attribute item breaks the run).
//! - The receiver walk stops at a `block`, so a nested fn inside an impl
//!   method is a function qualified by its enclosing function, not a method
//!   of the impl's type (Rust's walk passes through).
//!
//! Trees with errors defer to the wasm extractor (policy `Defer` in
//! tree.rs — a new language starts there; the scanner asks the platform
//! about characters, so `Ascii` is the most it can claim once the walker
//! is proven on error trees).

use crate::buffers::{
    build_meta, edge_kind_index, node_kind_index, Arena, BoolFlags, EdgeRow, EmitOut, NodeRow,
    RefRow, Tables, FLAG_IS_ASYNC, FLAG_IS_EXPORTED, FLAG_IS_STATIC, NONE, NONE_STR,
};
use crate::docstring::preceding_docstring;
use crate::ids;
use crate::textutil as util;
use crate::tree::{Node, Parser};
use regex::Regex;
use std::collections::HashSet;
use std::sync::OnceLock;

/// JS `/<[^>]*>/g` — the non-nested generic strip of returnTypeOf.
fn generic_angle_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]*>").unwrap())
}
/// JS `/^[A-Za-z_]\w*$/` (ASCII \w — the regex crate's \w is Unicode).
fn simple_ident_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Za-z_][0-9A-Za-z_]*$").unwrap())
}

/// collapse (rattle.ts): JS `\s+` runs to one space, JS `trim()`, then a
/// cut to `cap - 1` UTF-16 units plus `…` past `cap` (a bare `.slice`, so
/// a cut inside a surrogate pair stores U+FFFD, as SQLite stores the
/// reference's lone half).
fn collapse(text: &str, cap: usize) -> String {
    let mut flat = String::with_capacity(text.len());
    let mut in_space = false;
    for c in text.chars() {
        if util::is_js_space(c) {
            if !in_space {
                flat.push(' ');
                in_space = true;
            }
        } else {
            flat.push(c);
            in_space = false;
        }
    }
    let flat = util::js_trim(&flat);
    if util::utf16_len(flat) > cap {
        let mut out = util::slice_utf16_stored(flat, cap - 1);
        out.push('…');
        out
    } else {
        flat.to_string()
    }
}

struct Scope {
    row: u32,
    kind: &'static str,
    name: String,
}

#[derive(Default)]
struct Extra {
    docstring: Option<String>,
    decorators: Option<String>,
    signature: Option<String>,
    return_type: Option<String>,
    qualified_name: Option<String>,
    visibility: Option<u8>,
    is_exported: Option<bool>,
    is_async: Option<bool>,
    is_static: Option<bool>,
}

/// Per-node metadata for the receiver-method owner lookup and
/// findNodeByName (mirrors the TS scans over `this.nodes` — FIRST match
/// wins, earlier-in-file only).
struct NodeMeta {
    kind: &'static str,
    name: String,
}

pub struct Walker<'t> {
    src: &'t str,
    file_path: &'t str,
    line_starts: util::LineStarts,
    arena: Arena,
    node_id_allocator: ids::NodeIdAllocator,
    tables: Tables,
    stack: Vec<Scope>,
    nodes_meta: Vec<NodeMeta>,
    node_count: usize,
}

pub fn extract(file_path: &str, source: &str) -> Result<EmitOut, String> {
    let grammar = crate::langs::grammar_for("rattle").ok_or("no rattle grammar")?;
    let t0 = std::time::Instant::now();
    let mut parser = Parser::new();
    parser
        .set_language(&grammar)
        .map_err(|e| format!("set_language(rattle) failed: {e}"))?;
    let tree = crate::tree::parse(&mut parser, source, "rattle")?;

    let mut w = Walker {
        src: source,
        file_path,
        line_starts: util::line_starts(source),
        arena: Arena::default(),
        node_id_allocator: ids::NodeIdAllocator::default(),
        tables: Tables::default(),
        stack: Vec::new(),
        nodes_meta: Vec::new(),
        node_count: 0,
    };

    let line_count = source.bytes().filter(|b| *b == b'\n').count() as u32 + 1;
    let base_name = file_path.rsplit(['/', '\\']).next().unwrap_or(file_path);
    let mut flags = BoolFlags::default();
    flags.set(FLAG_IS_EXPORTED, false);
    let file_id = w.arena.put(&ids::file_node_id(file_path));
    let name_ref = w.arena.put(base_name);
    let qn_ref = w.arena.put(file_path);
    w.tables.push_node(&NodeRow {
        kind: node_kind_index("file").unwrap(),
        visibility: 0,
        flags,
        start_line: 1,
        end_line: line_count,
        start_column: 0,
        end_column: 0,
        name: name_ref,
        qualified_name: qn_ref,
        id: file_id,
        docstring: NONE_STR,
        signature: NONE_STR,
        decorators: NONE_STR,
        type_parameters: NONE_STR,
        return_type: NONE_STR,
        extra_json: NONE_STR,
    });
    w.nodes_meta.push(NodeMeta { kind: "file", name: base_name.to_string() });
    w.node_count = 1;
    w.stack.push(Scope { row: 0, kind: "file", name: base_name.to_string() });

    w.visit_node(tree.root_node());
    w.stack.pop();

    // TreeSitterExtractor.extract: a tree with an error that gave no symbol
    // carries the reference's parse warning. (Under policy Defer an error
    // tree never reaches the walker; this keeps the shape if the policy
    // is ever raised.)
    let errors = if tree.root_node().has_error() && w.node_count <= 1 {
        w.arena.put(&crate::tree::no_symbols_warning(file_path))
    } else {
        NONE_STR
    };
    let duration_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let meta = build_meta(&w.tables, w.arena.len(), errors, duration_ms);
    Ok(EmitOut {
        meta,
        nodes: w.tables.nodes,
        edges: w.tables.edges,
        refs: w.tables.refs,
        arena: w.arena.into_vec(),
    })
}

impl<'t> Walker<'t> {
    fn text(&self, node: Node) -> &'t str {
        &self.src[node.byte_range()]
    }
    fn line_of(&self, node: Node) -> u32 {
        node.start_position().row as u32 + 1
    }
    fn col_of(&self, node: Node) -> u32 {
        util::col16(self.src, &self.line_starts, node.start_position().row, node.start_byte())
    }
    fn end_col_of(&self, node: Node) -> u32 {
        util::col16(self.src, &self.line_starts, node.end_position().row, node.end_byte())
    }
    fn top_row(&self) -> u32 {
        self.stack.last().map(|s| s.row).unwrap_or(0)
    }
    /// isInsideClassLikeNode — stack TOP only, file doesn't count.
    fn inside_class_like(&self) -> bool {
        self.stack.last().map(|s| {
            matches!(
                s.kind,
                "class" | "struct" | "union" | "interface" | "trait" | "enum" | "module"
                    | "enum_member"
            )
        }).unwrap_or(false)
    }

    fn push_ref_at(&mut self, from_row: u32, name: &str, kind_code: u8, node: Node) {
        let name_ref = self.arena.put(name);
        self.tables.push_ref(&RefRow {
            from_idx: from_row,
            kind: kind_code,
            line: self.line_of(node),
            column: self.col_of(node),
            reference_name: name_ref,
            candidates: NONE_STR,
            from_id_str: NONE_STR,
        });
    }

    /// createNode, with rattleExtractor.extractModifiers merged into the
    /// decorators as the reference merges it: a `ghost_item` carries
    /// `ghost`, a `macro_definition` carries `macro`, an `asm` function
    /// carries `asm`.
    fn create_node(
        &mut self,
        kind: &'static str,
        name: &str,
        node: Node<'t>,
        extra: Extra,
    ) -> Option<u32> {
        if name.is_empty() {
            return None;
        }
        let start_line = self.line_of(node);
        let column = self.col_of(node);
        let id = self.node_id_allocator.generate(self.file_path, kind, name, start_line, column);
        let end_line = node.end_position().row as u32 + 1;

        let qualified = extra.qualified_name.unwrap_or_else(|| {
            let mut parts: Vec<&str> = Vec::new();
            for s in &self.stack {
                if s.kind != "file" {
                    parts.push(&s.name);
                }
            }
            let mut qn = parts.join("::");
            if !qn.is_empty() {
                qn.push_str("::");
            }
            qn.push_str(name);
            qn
        });

        let mut decorators = extra.decorators;
        let mods: Option<&str> = match node.kind() {
            "ghost_item" => Some("ghost"),
            "macro_definition" => Some("macro"),
            "function_item" | "function_signature_item"
                if self.modifier_words(node).iter().any(|w| w == "asm") =>
            {
                Some("asm")
            }
            _ => None,
        };
        if let Some(m) = mods {
            decorators = Some(match decorators {
                Some(existing) => format!("{existing}\0{m}"),
                None => m.to_string(),
            });
        }

        let mut flags = BoolFlags::default();
        if let Some(v) = extra.is_exported {
            flags.set(FLAG_IS_EXPORTED, v);
        }
        if let Some(v) = extra.is_async {
            flags.set(FLAG_IS_ASYNC, v);
        }
        if let Some(v) = extra.is_static {
            flags.set(FLAG_IS_STATIC, v);
        }
        let name_ref = self.arena.put(name);
        let qn_ref = self.arena.put(&qualified);
        let id_ref = self.arena.put(&id);
        let doc_ref = self.arena.put_opt(extra.docstring.as_deref());
        let sig_ref = self.arena.put_opt(extra.signature.as_deref());
        let decorators_ref = self.arena.put_opt(decorators.as_deref());
        let ret_ref = self.arena.put_opt(extra.return_type.as_deref());
        let row = self.tables.push_node(&NodeRow {
            kind: node_kind_index(kind).unwrap(),
            visibility: extra.visibility.unwrap_or(0),
            flags,
            start_line,
            end_line,
            start_column: column,
            end_column: self.end_col_of(node),
            name: name_ref,
            qualified_name: qn_ref,
            id: id_ref,
            docstring: doc_ref,
            signature: sig_ref,
            decorators: decorators_ref,
            type_parameters: NONE_STR,
            return_type: ret_ref,
            extra_json: NONE_STR,
        });
        self.nodes_meta.push(NodeMeta { kind, name: name.to_string() });
        self.node_count += 1;

        let parent_row = self.top_row();
        self.tables.push_edge(&EdgeRow {
            source_idx: parent_row,
            target_idx: row,
            kind: edge_kind_index("contains").unwrap(),
            provenance: 0,
            line: NONE,
            column: NONE,
            metadata_json: NONE_STR,
            source_id_str: NONE_STR,
            target_id_str: NONE_STR,
        });
        Some(row)
    }

    /// extractName — nameField `name`, else the identifier-like child scan.
    fn extract_name(&self, node: Node) -> String {
        if let Some(name_node) = node.child_by_field_name("name") {
            return self.text(name_node).to_string();
        }
        for c in node.named_children(&mut node.walk()) {
            if matches!(c.kind(), "identifier" | "type_identifier" | "simple_identifier" | "constant") {
                return self.text(c).to_string();
            }
        }
        "<anonymous>".to_string()
    }

    /// visibilityOf (rattle.ts): a direct `visibility_modifier` child whose
    /// text contains `pub` → public, else private; none → private. (A
    /// `ghost_item` takes no visibility modifier in the grammar — `pub
    /// ghost …` is a parse error in both arms and defers under policy
    /// Defer — so a ghost item always reads private here, as in the
    /// reference.)
    fn visibility_of(&self, node: Node) -> u8 {
        for c in node.children(&mut node.walk()) {
            if c.kind() == "visibility_modifier" {
                return if self.text(c).contains("pub") { 1 } else { 2 };
            }
        }
        2
    }

    fn is_public(&self, node: Node) -> bool {
        self.visibility_of(node) == 1
    }

    /// modifierWords (rattle.ts): the words inside `function_modifiers`.
    fn modifier_words(&self, node: Node) -> Vec<String> {
        let Some(mods) = node
            .named_children(&mut node.walk())
            .find(|c| c.kind() == "function_modifiers")
        else {
            return Vec::new();
        };
        let mut words = Vec::new();
        for child in mods.children(&mut mods.walk()) {
            match child.kind() {
                "asm_modifier" => words.push("asm".to_string()),
                "safe_modifier" => words.push("safe".to_string()),
                "extern_modifier" => words.push(collapse(self.text(child), 240)),
                // async / const / unsafe / default / final — the kind is the word.
                kind => words.push(kind.to_string()),
            }
        }
        words
    }

    /// docstringOf (rattle.ts): the `///` / `/**` run touching the
    /// declaration, stepping over attribute items. A plain comment
    /// detaches any doc comment above it.
    fn docstring_of(&self, node: Node) -> Option<String> {
        let mut lines: Vec<String> = Vec::new();
        let mut prev = node.prev_named_sibling();
        while let Some(p) = prev {
            if p.kind() == "attribute_item" {
                prev = p.prev_named_sibling();
                continue;
            }
            if p.kind() != "line_comment" && p.kind() != "block_comment" {
                break;
            }
            let text = util::js_trim(self.text(p));
            if let Some(rest) = text.strip_prefix("///") {
                lines.push(util::js_trim(rest).to_string());
            } else if text.starts_with("/**") {
                // text.replace(/^\/\*\*|\*\/$/g, '').trim()
                let mut t = text;
                if let Some(rest) = t.strip_prefix("/**") {
                    t = rest;
                }
                if let Some(rest) = t.strip_suffix("*/") {
                    t = rest;
                }
                lines.push(util::js_trim(t).to_string());
            } else {
                break;
            }
            prev = p.prev_named_sibling();
        }
        if lines.is_empty() {
            None
        } else {
            lines.reverse();
            Some(lines.join("\n"))
        }
    }

    /// getSignature (rattle.ts): modifier words + raw params + return
    /// type, collapsed to 400.
    fn signature_of(&self, node: Node) -> Option<String> {
        let params = node.child_by_field_name("parameters")?;
        let mods = self.modifier_words(node);
        let mut sig = String::new();
        if !mods.is_empty() {
            sig.push_str(&mods.join(" "));
            sig.push(' ');
        }
        sig.push_str(self.text(params));
        if let Some(rt) = node.child_by_field_name("return_type") {
            sig.push_str(" -> ");
            sig.push_str(self.text(rt));
        }
        Some(collapse(&sig, 400))
    }

    /// returnTypeOf (rattle.ts): as Rust's, plus `never_type` yields
    /// undefined.
    fn return_type_of(&self, node: Node) -> Option<String> {
        let mut rt = node.child_by_field_name("return_type")?;
        if rt.kind() == "reference_type" {
            rt = rt
                .named_children(&mut rt.walk())
                .find(|c| {
                    matches!(c.kind(), "type_identifier" | "scoped_type_identifier" | "generic_type")
                })
                .unwrap_or(rt);
        }
        if matches!(
            rt.kind(),
            "primitive_type" | "unit_type" | "tuple_type" | "never_type"
        ) {
            return None;
        }
        let text = util::js_trim(self.text(rt));
        let stripped = generic_angle_re().replace_all(text, "");
        let last = util::js_trim(stripped.split("::").last().unwrap_or(""));
        if last.is_empty() || !simple_ident_re().is_match(last) {
            return None;
        }
        Some(if last == "Self" { "self".to_string() } else { last.to_string() })
    }

    /// implTypeName (rattle.ts) — the implementing type's simple name from
    /// the grammar's `type` field; shapes naming no single type → None.
    fn impl_type_name(&self, ty: Option<Node>) -> Option<String> {
        let ty = ty?;
        match ty.kind() {
            "type_identifier" | "identifier" => Some(self.text(ty).to_string()),
            "generic_type" => self.impl_type_name(ty.child_by_field_name("type")),
            "scoped_type_identifier" | "scoped_identifier" => {
                self.impl_type_name(ty.child_by_field_name("name"))
            }
            "reference_type" => self.impl_type_name(ty.child_by_field_name("type")),
            _ => None,
        }
    }

    /// implItemOwner (rattle.ts): the type an item written directly in an
    /// `impl` block belongs to; a type no single name stands for is
    /// written as the impl writes it, collapsed.
    fn impl_item_owner(&self, node: Node) -> Option<String> {
        let list = node.parent().filter(|p| p.kind() == "declaration_list")?;
        let imp = list.parent().filter(|p| p.kind() == "impl_item")?;
        let mut ty = imp.child_by_field_name("type")?;
        while ty.kind() == "reference_type" {
            ty = ty.child_by_field_name("type")?;
        }
        self.impl_type_name(Some(ty))
            .or_else(|| Some(collapse(self.text(ty), 240)))
    }

    /// getReceiverType (rattle.ts): the nearest enclosing impl block names
    /// the receiver; the walk stops at a function body (`block`) or the
    /// file, so a nested fn is not qualified by an outer impl.
    fn receiver_type_of(&self, node: Node) -> Option<String> {
        let mut parent = node.parent();
        while let Some(p) = parent {
            if p.kind() == "block" || p.kind() == "source_file" {
                return None;
            }
            if p.kind() == "impl_item" {
                return self.impl_type_name(p.child_by_field_name("type"));
            }
            parent = p.parent();
        }
        None
    }

    /// isStatic (rattle.ts) for a function: an associated function (in an
    /// impl/trait, no `self` parameter) is static.
    fn is_static_fn(&self, node: Node) -> bool {
        if node.kind() == "static_item" {
            return true;
        }
        let parent = node
            .parent()
            .filter(|p| p.kind() == "declaration_list")
            .and_then(|p| p.parent());
        match parent {
            Some(p) if p.kind() == "impl_item" || p.kind() == "trait_item" => {
                let params = node.child_by_field_name("parameters");
                !params
                    .map(|params| {
                        params
                            .named_children(&mut params.walk())
                            .any(|c| c.kind() == "self_parameter")
                    })
                    .unwrap_or(false)
            }
            _ => false,
        }
    }

    /// collectTypeNames (rattle.ts): bare type names inside a type
    /// subtree; an `antt_block` is opaque; depth-capped at 12.
    fn collect_type_names(&self, node: Node, out: &mut Vec<String>, depth: u32) {
        stack_guard!();
        if depth > 12 || node.kind() == "antt_block" {
            return;
        }
        match node.kind() {
            "type_identifier" => {
                let name = self.text(node);
                if !name.is_empty() && name != "Self" {
                    out.push(name.to_string());
                }
            }
            "scoped_type_identifier" => {
                if let Some(name) = node.child_by_field_name("name") {
                    out.push(self.text(name).to_string());
                }
            }
            _ => {
                for child in node.named_children(&mut node.walk()) {
                    self.collect_type_names(child, out, depth + 1);
                }
            }
        }
    }

    /// emitTypeRefs (rattle.ts): one deduplicated ref per type name, at
    /// the type node's position.
    fn emit_type_refs(&mut self, from_row: u32, type_node: Option<Node>, kind_code: u8) {
        let Some(type_node) = type_node else { return };
        let mut names = Vec::new();
        self.collect_type_names(type_node, &mut names, 0);
        let mut seen: HashSet<String> = HashSet::new();
        for name in names {
            if seen.insert(name.clone()) {
                self.push_ref_at(from_row, &name, kind_code, type_node);
            }
        }
    }

    // --- visitNode ------------------------------------------------------------

    fn visit_node(&mut self, node: Node<'t>) {
        stack_guard!();
        // The language hook claims its shapes first (rattle.ts visitNode).
        match node.kind() {
            // Opaque spec text: no symbols, no calls.
            "contract_clause" | "clause_list" | "antt_block" | "ghost_use"
            | "prove_expression" => return,
            "const_item" | "static_item" | "ghost_item" => {
                self.visit_value_item(node);
                return;
            }
            "type_item" | "associated_type" => {
                self.visit_type_alias(node);
                return;
            }
            "trait_item" => {
                self.visit_trait(node);
                return;
            }
            "field_declaration" => {
                self.visit_field(node);
                return;
            }
            "enum_variant" => {
                self.visit_enum_variant(node);
                return;
            }
            "macro_definition" => {
                if let Some(name_node) = node.child_by_field_name("name") {
                    let name = self.text(name_node).to_string();
                    self.create_node(
                        "constant",
                        &name,
                        node,
                        Extra {
                            docstring: self.docstring_of(node),
                            signature: Some(format!("macro_rules! {name}")),
                            visibility: Some(self.visibility_of(node)),
                            ..Extra::default()
                        },
                    );
                }
                return;
            }
            "function_item" | "function_signature_item" => {
                let container = node
                    .parent()
                    .filter(|p| p.kind() == "declaration_list")
                    .and_then(|p| p.parent());
                if matches!(container.map(|c| c.kind()), Some("mod_item" | "foreign_mod_item")) {
                    self.visit_free_function(node);
                    return;
                }
                // impl/trait methods and top-level functions: the core path.
            }
            "foreign_mod_item" => {
                // `extern "C" { fn …; }`: the declarations inside are the symbols.
                if let Some(body) = node.child_by_field_name("body") {
                    for child in body.named_children(&mut body.walk()) {
                        self.visit_node(child);
                    }
                }
                return;
            }
            _ => {}
        }

        let kind = node.kind();
        let mut skip_children = false;
        if matches!(kind, "function_item" | "function_signature_item") {
            if self.inside_class_like() {
                self.extract_method(node);
            } else {
                self.extract_function(node);
            }
            skip_children = true;
        } else if kind == "mod_item" {
            // classTypes + classifyClassNode: a module.
            self.extract_module(node);
            skip_children = true;
        } else if kind == "struct_item" {
            self.extract_aggregate(node, "struct");
            skip_children = true;
        } else if kind == "union_item" {
            self.extract_aggregate(node, "union");
            skip_children = true;
        } else if kind == "enum_item" {
            self.extract_enum(node);
            skip_children = true;
        } else if matches!(kind, "use_declaration" | "extern_crate_declaration") {
            self.extract_import(node);
            // The import branch never sets skipChildren.
        } else if kind == "call_expression" {
            self.extract_call(node);
        } else if kind == "struct_expression" {
            self.extract_instantiation(node);
        } else if kind == "impl_item" {
            // Emits the implements back-reference; children are visited at
            // the enclosing scope (impl pushes nothing on the stack).
            self.extract_impl_item(node);
        }

        if !skip_children {
            for c in node.named_children(&mut node.walk()) {
                self.visit_node(c);
            }
        }
    }

    // --- claimed declarations (rattle.ts) --------------------------------------

    /// visitValueItem: `const` / `static` / `ghost` items.
    fn visit_value_item(&mut self, node: Node<'t>) {
        let Some(name_node) = node.child_by_field_name("name") else {
            return;
        };
        let name = self.text(name_node).to_string();
        let type_node = node.child_by_field_name("type");
        let is_mut_static = node.kind() == "static_item"
            && node
                .named_children(&mut node.walk())
                .any(|c| c.kind() == "mutable_specifier");
        let kind = if node.kind() == "const_item"
            || (node.kind() == "static_item" && !is_mut_static)
        {
            "constant"
        } else {
            "variable"
        };
        let keyword = match node.kind() {
            "const_item" => "const",
            "static_item" => "static",
            _ => "ghost",
        };
        let owner = self.impl_item_owner(node);
        let signature = match type_node {
            Some(t) if t.kind() != "antt_block" => {
                collapse(&format!("{keyword} {name}: {}", self.text(t)), 240)
            }
            _ => format!("{keyword} {name}"),
        };
        let Some(row) = self.create_node(
            kind,
            &name,
            node,
            Extra {
                docstring: self.docstring_of(node),
                signature: Some(signature),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                is_static: Some(node.kind() == "static_item"),
                qualified_name: owner.map(|o| format!("{o}::{name}")),
                ..Extra::default()
            },
        ) else {
            return;
        };
        if let Some(t) = type_node {
            if t.kind() != "antt_block" {
                self.emit_type_refs(row, Some(t), edge_kind_index("references").unwrap());
            }
        }
        if let Some(value) = node.child_by_field_name("value") {
            if value.kind() != "antt_block" {
                self.stack.push(Scope { row, kind, name });
                self.visit_function_body(value);
                self.stack.pop();
            }
        }
    }

    /// visitTypeAlias: `type X = …;` and associated types.
    fn visit_type_alias(&mut self, node: Node<'t>) {
        let Some(name_node) = node.child_by_field_name("name") else {
            return;
        };
        let name = self.text(name_node).to_string();
        let type_node = node.child_by_field_name("type");
        let bounds = node.child_by_field_name("bounds");
        let owner = self.impl_item_owner(node);
        let signature = collapse(
            &match (type_node, bounds) {
                (Some(t), _) => format!("type {name} = {}", self.text(t)),
                (None, Some(b)) => format!("type {name}: {}", self.text(b)),
                (None, None) => format!("type {name}"),
            },
            240,
        );
        if let Some(row) = self.create_node(
            "type_alias",
            &name,
            node,
            Extra {
                docstring: self.docstring_of(node),
                signature: Some(signature),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                qualified_name: owner.map(|o| format!("{o}::{name}")),
                ..Extra::default()
            },
        ) {
            let refs = edge_kind_index("references").unwrap();
            self.emit_type_refs(row, type_node, refs);
            self.emit_type_refs(row, bounds, refs);
        }
    }

    /// visitTrait: kind `trait`, supertrait bounds as extends refs.
    fn visit_trait(&mut self, node: Node<'t>) {
        let Some(name_node) = node.child_by_field_name("name") else {
            return;
        };
        let name = self.text(name_node).to_string();
        let bounds = node.child_by_field_name("bounds");
        let Some(row) = self.create_node(
            "trait",
            &name,
            node,
            Extra {
                docstring: self.docstring_of(node),
                signature: bounds
                    .map(|b| collapse(&format!("trait {name}: {}", self.text(b)), 240)),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                ..Extra::default()
            },
        ) else {
            return;
        };
        self.emit_type_refs(row, bounds, edge_kind_index("extends").unwrap());
        if let Some(body) = node.child_by_field_name("body") {
            self.stack.push(Scope { row, kind: "trait", name });
            for child in body.named_children(&mut body.walk()) {
                self.visit_node(child);
            }
            self.stack.pop();
        }
    }

    /// visitField: struct/union/enum-variant fields; ghost fields mint
    /// no node.
    fn visit_field(&mut self, node: Node<'t>) {
        let type_node = node.child_by_field_name("type");
        if type_node.map(|t| t.kind()) == Some("antt_block") {
            return;
        }
        let Some(name_node) = node.child_by_field_name("name") else {
            return;
        };
        let name = self.text(name_node).to_string();
        let signature = match type_node {
            Some(t) => collapse(&format!("{name}: {}", self.text(t)), 240),
            None => name.clone(),
        };
        if let Some(row) = self.create_node(
            "field",
            &name,
            node,
            Extra {
                docstring: self.docstring_of(node),
                signature: Some(signature),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                ..Extra::default()
            },
        ) {
            self.emit_type_refs(row, type_node, edge_kind_index("references").unwrap());
        }
    }

    /// visitEnumVariant: variants, with their named fields under them.
    fn visit_enum_variant(&mut self, node: Node<'t>) {
        let Some(name_node) = node.child_by_field_name("name") else {
            return;
        };
        let name = self.text(name_node).to_string();
        let body = node.child_by_field_name("body");
        let Some(row) = self.create_node(
            "enum_member",
            &name,
            node,
            Extra {
                docstring: self.docstring_of(node),
                signature: body
                    .map(|b| collapse(&format!("{name}{}", self.text(b)), 240)),
                visibility: Some(self.visibility_of(node)),
                ..Extra::default()
            },
        ) else {
            return;
        };
        let Some(body) = body else { return };
        if body.kind() == "ordered_field_declaration_list" {
            self.emit_type_refs(row, Some(body), edge_kind_index("references").unwrap());
        } else {
            self.stack.push(Scope { row, kind: "enum_member", name });
            for child in body.named_children(&mut body.walk()) {
                self.visit_node(child);
            }
            self.stack.pop();
        }
    }

    /// visitFreeFunction: a free function in a `mod` or `extern` block —
    /// a function, qualified by containment, with type refs from its
    /// parameters and return type (the core path emits none for rattle).
    fn visit_free_function(&mut self, node: Node<'t>) {
        let Some(name_node) = node.child_by_field_name("name") else {
            return;
        };
        let name = self.text(name_node).to_string();
        let Some(row) = self.create_node(
            "function",
            &name,
            node,
            Extra {
                docstring: self.docstring_of(node),
                signature: self.signature_of(node),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                is_async: Some(self.modifier_words(node).iter().any(|w| w == "async")),
                return_type: self.return_type_of(node),
                ..Extra::default()
            },
        ) else {
            return;
        };
        let refs = edge_kind_index("references").unwrap();
        self.emit_type_refs(row, node.child_by_field_name("parameters"), refs);
        self.emit_type_refs(row, node.child_by_field_name("return_type"), refs);
        if let Some(body) = node.child_by_field_name("body") {
            self.stack.push(Scope { row, kind: "function", name });
            self.visit_function_body(body);
            self.stack.pop();
        }
    }

    // --- core declarations ------------------------------------------------------

    /// extractFunction: a receiver (in an impl) makes it a method.
    fn extract_function(&mut self, node: Node<'t>) {
        let receiver = self.receiver_type_of(node);
        self.extract_function_with(node, receiver);
    }

    fn extract_function_with(&mut self, node: Node<'t>, receiver: Option<String>) {
        stack_guard!();
        if receiver.as_deref().is_some_and(|r| !r.is_empty()) {
            self.extract_method_with(node, receiver);
            return;
        }
        let name = self.extract_name(node);
        if name == "<anonymous>" {
            if let Some(body) = node.child_by_field_name("body") {
                self.visit_function_body(body);
            }
            return;
        }
        self.emit_function(node, name, "function", None, true);
    }

    /// extractMethod: inside a class-like scope or with a receiver;
    /// otherwise extractFunction.
    fn extract_method(&mut self, node: Node<'t>) {
        let receiver = self.receiver_type_of(node);
        self.extract_method_with(node, receiver);
    }

    fn extract_method_with(&mut self, node: Node<'t>, receiver: Option<String>) {
        stack_guard!();
        let receiver = receiver.filter(|r| !r.is_empty());
        if !self.inside_class_like() && receiver.is_none() {
            self.extract_function_with(node, None);
            return;
        }
        let name = self.extract_name(node);
        self.emit_function(node, name, "method", receiver, false);
    }

    /// The node of a core function or method and the walk of its body.
    /// `exported` is the function path's isExported hook; the method path
    /// leaves it absent (methodsAreTopLevel is unset).
    fn emit_function(
        &mut self,
        node: Node<'t>,
        name: String,
        kind: &'static str,
        receiver: Option<String>,
        exported: bool,
    ) {
        let extra = Extra {
            docstring: preceding_docstring(node, self.src),
            signature: self.signature_of(node),
            visibility: Some(self.visibility_of(node)),
            is_exported: if exported { Some(self.is_public(node)) } else { None },
            is_async: Some(self.modifier_words(node).iter().any(|w| w == "async")),
            is_static: Some(self.is_static_fn(node)),
            return_type: self.return_type_of(node),
            qualified_name: receiver.as_ref().map(|r| format!("{r}::{name}")),
            ..Extra::default()
        };
        let Some(row) = self.create_node(kind, &name, node, extra) else {
            return;
        };

        // Contains edge from the owner: receiver present AND not
        // class-like — FIRST earlier-in-file struct/union/class/enum/trait
        // of the receiver's name.
        if !self.inside_class_like() {
            if let Some(receiver) = &receiver {
                let owner_row = self
                    .nodes_meta
                    .iter()
                    .position(|m| {
                        m.name == *receiver
                            && matches!(m.kind, "struct" | "union" | "class" | "enum" | "trait")
                    })
                    .map(|i| i as u32);
                if let Some(owner_row) = owner_row {
                    self.tables.push_edge(&EdgeRow {
                        source_idx: owner_row,
                        target_idx: row,
                        kind: edge_kind_index("contains").unwrap(),
                        provenance: 0,
                        line: NONE,
                        column: NONE,
                        metadata_json: NONE_STR,
                        source_id_str: NONE_STR,
                        target_id_str: NONE_STR,
                    });
                }
            }
        }

        self.stack.push(Scope { row, kind, name });
        if let Some(body) = node.child_by_field_name("body") {
            self.visit_function_body(body);
        }
        self.stack.pop();
    }

    /// extractClass with kind `module` (a `mod_item`): bodiless mods mint
    /// a node too, their own children visited under it.
    fn extract_module(&mut self, node: Node<'t>) {
        stack_guard!();
        let name = self.extract_name(node);
        let Some(row) = self.create_node(
            "module",
            &name,
            node,
            Extra {
                docstring: preceding_docstring(node, self.src),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                ..Extra::default()
            },
        ) else {
            return;
        };
        self.extract_inheritance(node, row);
        let body = node.child_by_field_name("body").unwrap_or(node);
        self.stack.push(Scope { row, kind: "module", name });
        for c in body.named_children(&mut body.walk()) {
            self.visit_node(c);
        }
        self.stack.pop();
    }

    /// extractAggregate: a struct or union; a unit struct has no body and
    /// is still a complete definition (allowBodilessStruct).
    fn extract_aggregate(&mut self, node: Node<'t>, kind: &'static str) {
        stack_guard!();
        let name = self.extract_name(node);
        let Some(row) = self.create_node(
            kind,
            &name,
            node,
            Extra {
                docstring: preceding_docstring(node, self.src),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                ..Extra::default()
            },
        ) else {
            return;
        };
        self.extract_inheritance(node, row);
        let Some(body) = node.child_by_field_name("body") else {
            return;
        };
        self.stack.push(Scope { row, kind, name });
        for c in body.named_children(&mut body.walk()) {
            self.visit_node(c);
        }
        self.stack.pop();
    }

    /// extractEnum: body required; variants route through the hook.
    fn extract_enum(&mut self, node: Node<'t>) {
        stack_guard!();
        let Some(body) = node.child_by_field_name("body") else {
            return;
        };
        let name = self.extract_name(node);
        let Some(row) = self.create_node(
            "enum",
            &name,
            node,
            Extra {
                docstring: preceding_docstring(node, self.src),
                visibility: Some(self.visibility_of(node)),
                is_exported: Some(self.is_public(node)),
                ..Extra::default()
            },
        ) else {
            return;
        };
        self.extract_inheritance(node, row);
        self.stack.push(Scope { row, kind: "enum", name });
        for c in body.named_children(&mut body.walk()) {
            self.visit_node(c);
        }
        self.stack.pop();
    }

    /// extractInterface — the core trait path, reached only from the body
    /// walker (a trait written inside a function): kind `trait`, no
    /// signature or visibility, inheritance from `trait_bounds`.
    fn extract_interface(&mut self, node: Node<'t>) {
        stack_guard!();
        let name = self.extract_name(node);
        let Some(row) = self.create_node(
            "trait",
            &name,
            node,
            Extra {
                docstring: preceding_docstring(node, self.src),
                is_exported: Some(self.is_public(node)),
                ..Extra::default()
            },
        ) else {
            return;
        };
        self.extract_inheritance(node, row);
        let body = node.child_by_field_name("body").unwrap_or(node);
        self.stack.push(Scope { row, kind: "trait", name });
        for c in body.named_children(&mut body.walk()) {
            self.visit_node(c);
        }
        self.stack.pop();
    }

    /// extractImport via the rattle hook: one import node named by the
    /// full path as written (glob/grouped/aliased/pub included), the
    /// statement as signature, and one `imports` ref from the enclosing
    /// scope. No per-leaf binding refs (that pass is Rust-gated).
    fn extract_import(&mut self, node: Node<'t>) {
        let signature = util::js_trim(self.text(node)).to_string();
        let module_name = if node.kind() == "extern_crate_declaration" {
            match node.child_by_field_name("name") {
                Some(name) => self.text(name).to_string(),
                None => signature.clone(),
            }
        } else {
            match node.child_by_field_name("argument") {
                None => signature.clone(),
                Some(argument) => {
                    let path = if argument.kind() == "use_as_clause" {
                        argument.child_by_field_name("path").unwrap_or(argument)
                    } else {
                        argument
                    };
                    collapse(self.text(path), 240)
                }
            }
        };
        self.create_node(
            "import",
            &module_name.clone(),
            node,
            Extra { signature: Some(signature), ..Extra::default() },
        );
        if !module_name.is_empty() {
            let parent = self.top_row();
            self.push_ref_at(parent, &module_name, edge_kind_index("imports").unwrap(), node);
        }
    }

    /// extractCall — the generic path as rattle reaches it (every
    /// Rust-gated refinement absent; see the module header).
    fn extract_call(&mut self, node: Node<'t>) {
        if self.stack.is_empty() {
            return;
        }
        let func = node
            .child_by_field_name("function")
            .or_else(|| node.named_child(0));
        let mut callee_name = String::new();
        if let Some(func) = func {
            if func.kind() == "field_expression" {
                let property = func
                    .child_by_field_name("property")
                    .or_else(|| func.child_by_field_name("field"))
                    .or_else(|| func.named_child(1));
                if let Some(property) = property {
                    let method_name = self.text(property);
                    let receiver = func
                        .child_by_field_name("object")
                        .or_else(|| func.child_by_field_name("operand"))
                        .or_else(|| func.child_by_field_name("argument"))
                        .or_else(|| func.named_child(0));
                    if let Some(r) = receiver {
                        if is_literal_receiver(r.kind()) {
                            return;
                        }
                    }
                    match receiver {
                        Some(r)
                            if matches!(
                                r.kind(),
                                "identifier" | "simple_identifier" | "field_identifier"
                            ) =>
                        {
                            let receiver_name = self.text(r);
                            if matches!(receiver_name, "self" | "this" | "cls" | "super") {
                                callee_name = method_name.to_string();
                            } else {
                                callee_name = format!("{receiver_name}.{method_name}");
                            }
                        }
                        _ => {
                            callee_name = method_name.to_string();
                        }
                    }
                }
            } else {
                // scoped_identifier (turbofish kept), generic_function,
                // identifier, parenthesized — the text as written.
                callee_name = self.text(func).to_string();
            }
        }
        if !callee_name.is_empty() {
            if let Some(c) = util::paren_conversion().captures(&callee_name) {
                callee_name = c[1].to_string();
            }
            let from = self.top_row();
            self.push_ref_at(from, &callee_name.clone(), edge_kind_index("calls").unwrap(), node);
        }
    }

    /// extractInstantiation — struct_expression via the generic path.
    fn extract_instantiation(&mut self, node: Node<'t>) {
        if self.stack.is_empty() {
            return;
        }
        let ctor = node
            .child_by_field_name("constructor")
            .or_else(|| node.child_by_field_name("type"))
            .or_else(|| node.child_by_field_name("name"))
            .or_else(|| node.named_child(0));
        let Some(ctor) = ctor else { return };

        let mut class_name = self.text(ctor).to_string();
        if let Some(lt) = class_name.find('<') {
            if lt > 0 {
                class_name.truncate(lt);
            }
        }
        let last_dot = class_name.rfind('.').map(|i| i as i64).unwrap_or(-1);
        let last_colon = class_name.rfind("::").map(|i| i as i64).unwrap_or(-1);
        let last = last_dot.max(last_colon);
        if last >= 0 {
            class_name = class_name[(last + 1) as usize..].to_string();
            if let Some(rest) = class_name.strip_prefix(&[':', '.'][..]) {
                class_name = rest.to_string();
            }
        }
        let class_name = util::js_trim(&class_name).to_string();
        if !class_name.is_empty() {
            let from = self.top_row();
            self.push_ref_at(
                from,
                &class_name,
                edge_kind_index("instantiates").unwrap(),
                node,
            );
        }
    }

    /// extractInheritance — the rattle-reachable cases: `trait_bounds`
    /// (a scoped bound matches no case and is dropped) and the
    /// field_declaration_list recursion.
    fn extract_inheritance(&mut self, node: Node<'t>, class_row: u32) {
        stack_guard!();
        let extends_kind = edge_kind_index("extends").unwrap();
        for child in node.named_children(&mut node.walk()) {
            match child.kind() {
                "trait_bounds" => {
                    for bound in child.named_children(&mut child.walk()) {
                        let type_node: Option<Node> = match bound.kind() {
                            "type_identifier" => Some(bound),
                            "generic_type" => bound
                                .named_children(&mut bound.walk())
                                .find(|c| c.kind() == "type_identifier"),
                            "higher_ranked_trait_bound" => {
                                let generic = bound
                                    .named_children(&mut bound.walk())
                                    .find(|c| c.kind() == "generic_type");
                                generic
                                    .and_then(|g| {
                                        g.named_children(&mut g.walk())
                                            .find(|c| c.kind() == "type_identifier")
                                    })
                                    .or_else(|| {
                                        bound
                                            .named_children(&mut bound.walk())
                                            .find(|c| c.kind() == "type_identifier")
                                    })
                            }
                            _ => None,
                        };
                        if let Some(tn) = type_node {
                            let name = self.text(tn).to_string();
                            if !name.is_empty() {
                                self.push_ref_at(class_row, &name, extends_kind, tn);
                            }
                        }
                    }
                }
                "field_declaration_list" | "class_heritage" => {
                    self.extract_inheritance(child, class_row);
                }
                _ => {}
            }
        }
    }

    /// extractRustImplItem (not language-gated in the core): `impl Trait
    /// for Type` back-reference from the grammar's trait/type fields.
    /// Target = FIRST earlier struct/union/enum/class of the type's name;
    /// the ref is named by the trait's full text.
    fn extract_impl_item(&mut self, node: Node<'t>) {
        let Some(trait_node) = node.child_by_field_name("trait") else {
            return;
        };
        let trait_name = self.text(trait_node).to_string();
        let Some(type_name) = self.impl_type_name(node.child_by_field_name("type")) else {
            return;
        };
        let target_row = self
            .nodes_meta
            .iter()
            .position(|m| {
                m.name == type_name && matches!(m.kind, "struct" | "union" | "enum" | "class")
            })
            .map(|i| i as u32);
        if let Some(target_row) = target_row {
            self.push_ref_at(
                target_row,
                &trait_name,
                edge_kind_index("implements").unwrap(),
                trait_node,
            );
        }
    }

    // --- visitFunctionBody -----------------------------------------------------

    fn visit_function_body(&mut self, body: Node<'t>) {
        stack_guard!();
        self.visit_for_calls_and_structure(body);
    }

    /// The body walker: calls, instantiations, nested named fns and
    /// structural declarations. It does not consult the language hook, so
    /// a trait here takes the core interface path and opaque spec nodes
    /// are recursed into (their antt text has no named children).
    fn visit_for_calls_and_structure(&mut self, node: Node<'t>) {
        stack_guard!();
        let kind = node.kind();

        if kind == "call_expression" {
            self.extract_call(node);
        } else if kind == "struct_expression" {
            self.extract_instantiation(node);
        }

        if matches!(kind, "function_item" | "function_signature_item") {
            let name = self.extract_name(node);
            if !name.is_empty() && name != "<anonymous>" {
                self.extract_function(node);
                return;
            }
        }

        match kind {
            "mod_item" => {
                self.extract_module(node);
                return;
            }
            "struct_item" => {
                self.extract_aggregate(node, "struct");
                return;
            }
            "union_item" => {
                self.extract_aggregate(node, "union");
                return;
            }
            "enum_item" => {
                self.extract_enum(node);
                return;
            }
            "trait_item" => {
                self.extract_interface(node);
                return;
            }
            _ => {}
        }

        for c in node.named_children(&mut node.walk()) {
            self.visit_for_calls_and_structure(c);
        }
    }
}

/// LITERAL_RECEIVER_TYPES (shared table).
fn is_literal_receiver(kind: &str) -> bool {
    matches!(
        kind,
        "string" | "string_literal" | "interpreted_string_literal" | "raw_string_literal"
            | "template_string" | "concatenated_string" | "formatted_string" | "f_string"
            | "line_string_literal" | "string_content" | "heredoc_body"
            | "number" | "number_literal" | "integer" | "integer_literal" | "float"
            | "float_literal" | "int_literal" | "decimal_integer_literal" | "real_literal"
            | "char_literal" | "character_literal" | "rune_literal" | "regex" | "regex_literal"
            | "true" | "false" | "boolean_literal" | "bool_literal" | "none" | "null" | "nil"
            | "nil_literal" | "null_literal" | "undefined"
            | "list" | "list_literal" | "array" | "array_literal" | "array_creation_expression"
            | "dictionary" | "dict_literal" | "object" | "tuple" | "set"
    )
}

