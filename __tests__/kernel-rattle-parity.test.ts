/**
 * Kernel↔wasm Rattle extraction parity.
 *
 * Asserts the native walker (codegraph-kernel/src/rattle.rs) produces the
 * SAME ExtractionResult as the wasm TreeSitterExtractor with
 * languages/rattle.ts — nodes, edges, and unresolved refs compared as
 * canonicalized multisets, ids included — over the shapes rattle.ts claims
 * (contract clauses and prove blocks opaque, ghost items and ghost fields,
 * `asm fn` / `safe fn`, const/static kinds, module and extern free
 * functions, full-path imports, trait bounds as extends refs, the claimed
 * docstring run vs the core one, nested declarations in a function body,
 * macro_rules, impl/trait back-references) and two real `.rt` samples
 * (llm.rattle's probe.rt whole, and a trimmed q4k-asm kernel excerpt with
 * its requires/ensures/for clauses).
 *
 * Parity is against the RATTLE reference, not Rust's: the core paths gated
 * `language === 'rust'` (type-annotation refs on core functions, per-leaf
 * use bindings, function-as-value capture, turbofish stripping, receiver
 * chains) must stay absent, which the call/import cases pin.
 *
 * A file with a parse error defers to the wasm extractor (policy Defer —
 * the scanner asks the platform about characters; see
 * docs/design/kernel-error-trees.md), asserted below.
 *
 * Skips when no kernel binary is staged; CODEGRAPH_KERNEL_EXPECT=1 turns
 * that into a failure (kernel-scaffold.test.ts).
 */

import { describe, it, expect, beforeAll, beforeEach, afterEach } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { extractFromSource } from '../src/extraction';
import { initGrammars, loadGrammarsForLanguages } from '../src/extraction/grammars';
import { tryKernelExtract, resetKernelForTests, getKernel } from '../src/extraction/kernel';
import type { ExtractionResult } from '../src/types';

const KERNEL_PATH = path.join(
  __dirname,
  '..',
  'codegraph-kernel',
  'prebuilds',
  `${process.platform}-${process.arch}`,
  'codegraph-kernel.node'
);
const kernelBuilt = fs.existsSync(KERNEL_PATH);

function canon(result: ExtractionResult): { nodes: string[]; edges: string[]; refs: string[] } {
  return {
    nodes: result.nodes
      .map(({ updatedAt: _u, ...n }) => JSON.stringify(n, Object.keys(n).sort()))
      .sort(),
    edges: result.edges.map((e) => JSON.stringify(e, Object.keys(e).sort())).sort(),
    refs: result.unresolvedReferences
      .map((r) => JSON.stringify(r, Object.keys(r).sort()))
      .sort(),
  };
}

const ENV_KEYS = ['CODEGRAPH_KERNEL', 'CODEGRAPH_KERNEL_LANGS'] as const;
let savedEnv: Record<string, string | undefined>;

const CASES: Record<string, string> = {
  // A `ghost_item` takes no visibility modifier in the grammar: `pub ghost
  // state: …` is a parse error in both arms (the `pub` is an ERROR node),
  // which under policy Defer hands the whole file to wasm — a fixture
  // fault, not a walker one (CI run 52401834628).
  ghost: `
ghost limit: { ℕ };
ghost state: { bool } = { true };
ghost { specs.thing };
pub struct Even { n: u8, ghost even: { n % 2 ≡ 0 } }
`,
  contracts: `
pub fn max(x: u8, y: u8) -> u8
    requires { IsValid x }
    ensures { result ≡ specs.larger x y }
    ghost limit: { ℕ }
{
    helper(x);
    prove! { x > 0 };
    x
}
fn helper(x: u8) -> u8 { x }
pub asm fn asm_add(x: u8) -> u8 requires { true } ensures { true };
pub safe fn cleared(x: u8) -> u8 { x }
pub async fn fetch_it() {}
pub const fn const_fn() {}
extern "C" { fn foreign(x: u8) -> u8; pub fn foreign2(); }
`,
  values: `
/// The limit.
/// Second line.
pub const LIMIT: usize = compute();
const ALIAS: usize = LIMIT;
static TABLE: Table = Table::new();
pub static mut COUNTER: u32 = 0;
impl Limits { const MAX: u32 = OTHER; type Err = String; static S: u8 = 1; }
struct Limits;
`,
  types: `
pub type TokenId = u32;
type Alias = Vec<TokenId>;
trait Tr { type Item; type WithBound: Clone; const K: u8; fn m(&self); }
impl Tr for Foo { type Item = Bar; const K: u8 = 3; fn m(&self) {} }
struct Foo; struct Bar;
`,
  traitBounds: `
pub trait Repo: Clone + fmt::Debug + Generic<T> {
    fn find(&self, id: &str) -> Option<usize>;
    fn make() -> Self;
    fn with_default(&self) { self.find("x"); }
}
`,
  mods: `
pub mod inner {
    pub fn helper(x: u8) -> u8 { x }
    pub struct S { pub f: u8 }
    pub const C: u8 = 1;
    pub mod deep { pub fn deep_fn() {} }
}
mod declared;
pub(crate) mod crate_mod { fn hidden() {} }
`,
  imports: `
use mapped::Mapped;
use std::simd::prelude::*;
use std::collections::{HashMap, HashSet};
use a::B as C;
pub use std::fs::File;
use crate::thing;
use self::local::Thing;
extern crate alloc;
`,
  calls: `
fn main() {
    helper();
    enc.push(1);
    self.method();
    self.field.method();
    a.b.c();
    Foo::new().bar();
    Foo::make::<u8>();
    helper::<u8>();
    s.get::<u32>();
    "lit".len();
    (helper)();
    let x = Foo { n: 1 };
    let y = m::Bar { n: 2 };
    let z = Generic::<u8> { n: 3 };
    println!("{}", helper());
    routes![handler];
}
`,
  structs: `
/// Doc for S.
#[derive(Debug)]
pub struct S<T: Clone> where T: Debug {
    pub word: String,
    count: usize,
    ghost g: { true },
}
pub union U { pub a: u32, pub b: f32 }
struct Tuple(pub u32, String);
struct Unit;
pub enum E { A(u8), B, C { at: usize }, D = 4 }
`,
  docs: `
// plain comment
/// Doc one.
/// Doc two.
#[total]
pub fn documented() {}
/** Block doc. */
pub fn block_doc() {}
// detached

/// After blank.
pub fn after_blank() {}
`,
  nested: `
impl Foo {
    fn outer(&self) {
        fn inner() { helper(); }
        struct Local { x: u8 }
        enum LocalE { V }
        trait LocalT: Clone { fn t(&self); }
        mod local_mod { pub fn f() {} }
        inner();
    }
}
struct Foo;
fn helper() {}
`,
  macroDef: `
#[macro_export]
macro_rules! make_it { () => { 1 }; }
pub fn user() { make_it!(); }
`,
  impls: `
struct Generic<T> { v: T }
impl<T> Clone2 for Generic<T> { fn clone2(&self) {} }
impl fmt::Display for Generic<u8> { fn fmt(&self) {} }
impl Generic<u8> { fn inherent(&self) {} fn make() -> Self { todo() } }
trait Clone2 { fn clone2(&self); }
`,
  // llm.rattle archive/transformer-s0/probe.rt, whole.
  probeRt: `#![dialect(Rust)]
fn main() {
    let x: f32 = 1.5;
    println!("exp={} sqrt={} sin={} cos={} powf={}", x.exp(), (2.0f32).sqrt(), x.sin(), x.cos(), (1000000.0f32).powf(-0.5));
    println!("exp_bits={} sqrt_bits={}", x.exp().to_bits(), (2.0f32).sqrt().to_bits());
    let y: f64 = 1.5;
    println!("f64 exp={} sqrt={} sin={} cos={}", y.exp(), (2.0f64).sqrt(), y.sin(), y.cos());
    println!("fmt {:.6} {:.10}", x.exp(), x.exp());
}
`,
  // llm.rattle crates/q4k-asm/src/main.rt, trimmed: inner docs, targets
  // attribute, a contracted `asm fn` with a `for` clause, a scalar oracle.
  q4kAsm: `//! Stage A llm.rattle kernel: one verified AVX2 dot product.

#![targets("x86_64-linux")]

use std::time::Instant;

/// Exact integer dot.
#[total]
asm fn maddubs_dot(u: &[u8], q: &[i8]) -> i32
    requires {
        (length u.now ≡ length q.now)
        × (length u.now % 32 ≡ 0)
        × specs.AllU4 u.now
    }
    ensures { result ≡ specs.dot u.now q.now }
    for "x86-64-v3" { specs.maddubs_body }
{
    let mut acc: i32 = 0;
    let mut i = 0;
    while i < u.len() {
        acc += (u[i] as i32) * (q[i] as i32);
        i += 1;
    }
    acc
}

fn scalar_dot(u: &[u8], q: &[i8]) -> i32 {
    let start = Instant::now();
    let _ = start.elapsed();
    maddubs_dot(u, q)
}
`,
};

describe.skipIf(!kernelBuilt)('kernel Rattle extraction parity', () => {
  beforeAll(async () => {
    await initGrammars();
    await loadGrammarsForLanguages(['rattle']);
  });

  beforeEach(() => {
    savedEnv = Object.fromEntries(ENV_KEYS.map((k) => [k, process.env[k]]));
    resetKernelForTests();
  });

  afterEach(() => {
    for (const k of ENV_KEYS) {
      if (savedEnv[k] === undefined) delete process.env[k];
      else process.env[k] = savedEnv[k];
    }
    resetKernelForTests();
  });

  // Kernel extraction, or a failure that names the likely reason: under
  // policy Defer a native tree with a parse error is handed to wasm whole,
  // so a null usually means the fixture itself does not parse (debugTree's
  // first line is E for an error tree, C for a clean one) — not a walker
  // fault. A clean tree with a null is the walker/routing fault.
  function kernelOrFail(filePath: string, source: string): ExtractionResult {
    process.env.CODEGRAPH_KERNEL_LANGS = 'all';
    delete process.env.CODEGRAPH_KERNEL;
    const result = tryKernelExtract(filePath, source, 'rattle');
    if (result === null) {
      const dump = getKernel()?.debugTree?.('rattle', source, 'utf8', 10_000);
      const hint =
        dump === undefined
          ? 'no debugTree on the kernel binary'
          : dump[0] === 'E'
            ? 'native tree has a parse error (policy Defer hands it to wasm — check the fixture parses)'
            : 'native tree is clean — walker/routing fault';
      expect(result, `kernel extraction failed for ${filePath}: ${hint}`).not.toBeNull();
    }
    return result!;
  }

  function assertParity(filePath: string, source: string, minNodes = 3): void {
    const viaKernel = kernelOrFail(filePath, source);

    process.env.CODEGRAPH_KERNEL = '0';
    const viaWasm = extractFromSource(filePath, source, 'rattle');
    delete process.env.CODEGRAPH_KERNEL;

    const counts = `kernel ${viaKernel.nodes.length} nodes/${viaKernel.edges.length} edges/${viaKernel.unresolvedReferences.length} refs, wasm ${viaWasm.nodes.length}/${viaWasm.edges.length}/${viaWasm.unresolvedReferences.length}`;
    const k = canon(viaKernel);
    const w = canon(viaWasm);
    expect(k.nodes, `${filePath}: nodes (${counts})`).toEqual(w.nodes);
    expect(k.edges, `${filePath}: edges (${counts})`).toEqual(w.edges);
    expect(k.refs, `${filePath}: refs (${counts})`).toEqual(w.refs);
    expect(
      viaWasm.nodes.length,
      `${filePath}: wasm node floor ${minNodes} (${counts})`
    ).toBeGreaterThanOrEqual(minNodes);
  }

  // Vacuity floor per case: most fixtures mint file + ≥2 symbols. `calls`
  // and `probeRt` are one `fn main` each — file + main = 2 nodes in BOTH
  // arms (measured on the wasm extractor; their content is the refs and
  // the real-file parse), so their floor is 2, not the default 3.
  const MIN_NODES: Record<string, number> = { calls: 2, probeRt: 2 };

  it.each(Object.entries(CASES))('%s: kernel and wasm agree', (name, source) => {
    assertParity(`${name}.rt`, source, MIN_NODES[name] ?? 3);
  });

  it('contracts fixture CRLF parity', () => {
    assertParity('contracts.rt', CASES.contracts!.replace(/\n/g, '\r\n'));
    assertParity('q4kAsm.rt', CASES.q4kAsm!.replace(/\n/g, '\r\n'));
  });

  it('is not vacuous: the kernel itself mints the rattle shapes', () => {
    const contracts = kernelOrFail('contracts.rt', CASES.contracts!);
    const asmAdd = contracts.nodes.find((n) => n.name === 'asm_add');
    expect(asmAdd?.kind).toBe('function');
    expect(asmAdd?.decorators).toContain('asm');
    expect(contracts.nodes.find((n) => n.name === 'fetch_it')?.isAsync).toBe(true);
    const callNames = contracts.unresolvedReferences
      .filter((r) => r.referenceKind === 'calls')
      .map((r) => r.referenceName);
    expect(callNames).toContain('helper');

    const ghost = kernelOrFail('ghost.rt', CASES.ghost!);
    const limit = ghost.nodes.find((n) => n.name === 'limit');
    expect(limit?.kind).toBe('variable');
    expect(limit?.decorators).toContain('ghost');
    const state = ghost.nodes.find((n) => n.name === 'state');
    expect(state?.kind).toBe('variable');
    expect(state?.decorators).toContain('ghost');
    // The ghost struct field mints no field node.
    expect(ghost.nodes.some((n) => n.name === 'even')).toBe(false);

    const values = kernelOrFail('values.rt', CASES.values!);
    expect(values.nodes.find((n) => n.name === 'LIMIT')?.kind).toBe('constant');
    expect(values.nodes.find((n) => n.name === 'COUNTER')?.kind).toBe('variable');
    expect(values.nodes.find((n) => n.name === 'MAX')?.qualifiedName).toBe('Limits::MAX');

    const impls = kernelOrFail('impls.rt', CASES.impls!);
    const implements = impls.unresolvedReferences
      .filter((r) => r.referenceKind === 'implements')
      .map((r) => r.referenceName);
    expect(implements.sort()).toEqual(['Clone2', 'fmt::Display']);
  });

  // Policy Defer: a tree with a parse error is the wasm extractor's, whole.
  it('a file with a parse error defers to the wasm extractor', () => {
    const broken = 'fn f( {\n  return }} 12 (\n';
    process.env.CODEGRAPH_KERNEL_LANGS = 'all';
    delete process.env.CODEGRAPH_KERNEL;
    expect(tryKernelExtract('src/broken.rt', broken, 'rattle')).toBeNull();
    process.env.CODEGRAPH_KERNEL = '0';
    const viaWasm = extractFromSource('src/broken.rt', broken, 'rattle');
    delete process.env.CODEGRAPH_KERNEL;
    expect(viaWasm.nodes.some((n) => n.kind === 'file')).toBe(true);
  });
});
