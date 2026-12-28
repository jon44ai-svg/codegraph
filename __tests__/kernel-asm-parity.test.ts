/**
 * Kernel↔reference Assembly extraction parity.
 *
 * Asserts the native line walker (codegraph-kernel/src/asm.rs) produces the
 * SAME ExtractionResult as AsmExtractor (src/extraction/asm-extractor.ts):
 * nodes, edges and unresolved refs compared as full objects IN EMISSION
 * ORDER, ids included (a different order changes DB rowids, and resolution
 * iterates refs in rowid order). Assembly is grammar-less on both sides, so
 * the reference arm is AsmExtractor through extractFromSource with
 * CODEGRAPH_KERNEL=0, not a wasm grammar.
 *
 * The fixtures are the shapes __tests__/asm-extraction.test.ts pins — NASM,
 * the dos_header data label, opacity, macro invocation, struc fields,
 * comment stripping, GCN `.L` locals, the generated-.inc S_CBRANCH form,
 * AArch64 GAS, numeric locals, SASS predicates — plus the walker's own
 * edges: CRLF (the reference's anchored instruction pattern reads no
 * instruction from a CRLF line, so no call/branch reference mints; the
 * kernel keeps that), a BOM, alias-label chains and blank runs (the
 * label-kind lookahead), sections, exports declared after their label,
 * extern dedup and first-occurrence columns, block/%comment stripping, and
 * a generated file of some thousand labels. One documented difference: a
 * constant signature cut inside a surrogate pair (see its test).
 *
 * Routing is pinned too: asm is default-routed as a language in
 * contractInfo().languages; CODEGRAPH_KERNEL=0 and a binary that lists no
 * `asm` (every binary built before the walker) both leave the file to
 * AsmExtractor, on the decoded path and the parse worker's raw path alike.
 *
 * Skips when no kernel binary is staged; CODEGRAPH_KERNEL_EXPECT=1 turns
 * that into a failure instead of a skip.
 */

import { describe, it, expect, beforeEach, afterEach } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import { extractFromSource } from '../src/extraction';
import {
  tryKernelExtract,
  tryKernelExtractRaw,
  getKernel,
  decodeExtractBuffers,
  kernelRoutes,
  resetKernelForTests,
} from '../src/extraction/kernel';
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
const expectKernel = process.env.CODEGRAPH_KERNEL_EXPECT === '1';

/** Full objects in emission order — only the wall-clock timestamp is dropped. */
function ordered(result: ExtractionResult): { nodes: string[]; edges: string[]; refs: string[] } {
  return {
    nodes: result.nodes.map(({ updatedAt: _u, ...n }) => JSON.stringify(n, Object.keys(n).sort())),
    edges: result.edges.map((e) => JSON.stringify(e, Object.keys(e).sort())),
    refs: result.unresolvedReferences.map((r) => JSON.stringify(r, Object.keys(r).sort())),
  };
}

const ENV_KEYS = ['CODEGRAPH_KERNEL', 'CODEGRAPH_KERNEL_LANGS'] as const;
let savedEnv: Record<string, string | undefined>;

const crlf = (s: string): string => s.replace(/(?<!\r)\n/g, '\r\n');

it.runIf(expectKernel)('kernel binary must exist when CODEGRAPH_KERNEL_EXPECT=1', () => {
  expect(kernelBuilt, `expected kernel at ${KERNEL_PATH} — run scripts/build-kernel.sh`).toBe(true);
});

describe.skipIf(!kernelBuilt)('kernel Assembly extraction parity', () => {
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

  function assertParity(filePath: string, source: string, minNodes = 2): ExtractionResult {
    process.env.CODEGRAPH_KERNEL_LANGS = 'all';
    delete process.env.CODEGRAPH_KERNEL;
    const viaKernel = tryKernelExtract(filePath, source, 'asm');
    expect(viaKernel, `kernel extraction failed for ${filePath}`).not.toBeNull();

    process.env.CODEGRAPH_KERNEL = '0';
    const viaReference = extractFromSource(filePath, source, 'asm');
    delete process.env.CODEGRAPH_KERNEL;

    const k = ordered(viaKernel!);
    const r = ordered(viaReference);
    expect(k.nodes, `${filePath}: nodes`).toEqual(r.nodes);
    expect(k.edges, `${filePath}: edges`).toEqual(r.edges);
    expect(k.refs, `${filePath}: refs`).toEqual(r.refs);
    expect(viaKernel!.errors).toEqual(viaReference.errors);
    expect(viaReference.nodes.length).toBeGreaterThanOrEqual(minNodes);
    return viaKernel!;
  }

  const NASM = [
    '%include "constants.inc"',
    '%define STACK_SIZE 0x1000',
    '%define DOUBLE(x) ((x) * 2)',
    'MAX_RETRIES equ 3',
    '',
    'section .text',
    'global _start, write_cstr',
    'extern puts, g_ctx',
    '',
    '_start:',
    '    call write_cstr',
    '    call rax',
    '    jmp .done',
    '.done:',
    '    call puts',
    '    ret',
    '',
    'write_cstr:',
    '    test rsi, rsi',
    '    je .out',
    '.out:',
    '    ret',
    '',
    '%macro say 1',
    '    call puts',
    '%endmacro',
    '',
    'section .rodata',
    'msg_hello:',
    '    db "hello", 0',
    'handler_table:',
    '    dq write_cstr, _start',
    '',
    'section .bss',
    'buffer:',
    '    resb 256',
    '',
  ].join('\n');

  it('NASM: labels, locals, calls, branches, constants, macro, include, data', () => {
    const result = assertParity('boot.asm', NASM, 12);
    // Pinned on the KERNEL arm, so both arms drifting together can't lose them.
    const byName = (name: string) => result.nodes.filter((n) => n.name === name);
    expect(byName('_start')[0]?.kind).toBe('function');
    expect(byName('_start')[0]?.isExported).toBe(true);
    expect(byName('.done')[0]?.qualifiedName).toBe('_start.done');
    expect(byName('msg_hello')[0]?.kind).toBe('variable');
    expect(byName('say')[0]?.decorators).toEqual(['macro']);
    // Every reference carries the file's path and language, as the
    // reference's do (the ref row's file-path flag + file-language byte).
    expect(result.unresolvedReferences.every((r) => r.filePath === 'boot.asm' && r.language === 'asm')).toBe(true);
    // The file node's id is the allocator hash, not `file:<path>`.
    expect(result.nodes[0]?.kind).toBe('file');
    expect(result.nodes[0]?.id).not.toBe('file:boot.asm');
    expect(result.nodes[0]?.visibility).toBeUndefined();
  });

  it('NASM CRLF and BOM parity (CRLF mints labels but no instruction references)', () => {
    const result = assertParity('boot.asm', crlf(NASM), 12);
    expect(result.unresolvedReferences.filter((r) => r.referenceKind === 'calls')).toEqual([]);
    assertParity('boot.asm', '\uFEFF' + NASM, 12);
  });

  it('the dos_header shape: a data label with no section is a variable', () => {
    const result = assertParity(
      'uefi_loader.asm',
      ['org 0', 'dos_header:', "    db 'MZ'", '    dd pe_header', '', 'pe_header:', "    db 'PE', 0, 0", ''].join('\n'),
      3
    );
    expect(result.nodes.find((n) => n.name === 'dos_header')?.kind).toBe('variable');
  });

  it('opacity, macro invocation, struc fields, and comment stripping', () => {
    assertParity(
      'opaque.asm',
      ['section .text', 'worker:', '    mov rax, [rbx + rcx * 4]', '    lea rsi, [rel msg_hello]', '    cmp byte [rdi], 0', '    ret', ''].join('\n'),
      2
    );
    const invoked = assertParity(
      'invoke.asm',
      ['%macro say 1', '    call puts', '%endmacro', '', 'main:', '    say msg_hello', '    ret', ''].join('\n'),
      3
    );
    expect(invoked.unresolvedReferences.filter((r) => r.referenceName === 'say')).toEqual([]);
    const struc = assertParity(
      'abi.inc',
      ['struc Surface', '    .pixels: resq 1', '    .width: resd 1', 'endstruc', ''].join('\n'),
      4
    );
    expect(struc.nodes.filter((n) => n.kind === 'field').map((n) => n.qualifiedName)).toEqual([
      'Surface.pixels',
      'Surface.width',
    ]);
    assertParity(
      'c.asm',
      ['; call phantom_one', 'main: ; call phantom_two', '    db "a;b" ; call phantom_three', '    call real_target ; trailing', ''].join('\n'),
      2
    );
    // Block comments and %comment blocks, a string holding a comment mark.
    assertParity(
      'comments.asm',
      [
        '/* call phantom_one',
        '   call phantom_two */',
        '%comment',
        'call phantom_three',
        '%endcomment',
        'main:',
        "    db '/* not a comment */'",
        '    call real_target /* trailing */',
        '',
      ].join('\n'),
      2
    );
  });

  it('GCN .s locals and the generated-.inc S_CBRANCH form', () => {
    const gcn = assertParity(
      'argmax_kernel.s',
      ['// kd: name=argmax', '  s_load_dword s6, s[0:1], 0x8', '.Lscan:', '  s_cbranch_scc1 .Lscan', '  s_branch .Ldone', '.Ldone:', '  s_endpgm', ''].join('\n'),
      3
    );
    expect(gcn.nodes.find((n) => n.name === '.Lscan')?.qualifiedName).toBe('argmax_kernel.Lscan');
    const generated = assertParity(
      'argmax_kernel.inc',
      ['amd_argmax_code:', '    S_CBRANCH SOPP_CBRANCH_SCC1, .noidx ; s_cbranch_scc1 .Lnoidx', '.noidx:', '    S_BRA .noidx, PRED_PT, CTRL_ALU(5)', ''].join('\n'),
      3
    );
    expect(
      generated.unresolvedReferences.filter((r) => r.referenceKind === 'references').map((r) => r.referenceName)
    ).toEqual(['amd_argmax_code.noidx', 'amd_argmax_code.noidx']);
    // Lowercase s_bra is no branch in the reference; S_BRA is exact-case.
    assertParity('lower.s', ['main:', '    s_bra .done', '.done:', '    ret', ''].join('\n'), 3);
  });

  it('AArch64 GAS: .globl/.equ/.include, bl, b.cond/cbz, numeric locals', () => {
    const result = assertParity(
      'main.S',
      [
        '    .include "constants.inc"',
        '    .equ PAGE_SIZE, 4096',
        '    .text',
        '    .globl _start',
        '_start:',
        '    bl helper',
        '    cbz x0, .Ldone',
        '    tbz x1, #3, .Ldone',
        '    b.ne .Ldone',
        '.Ldone:',
        '    ret',
        'helper:',
        '    blr x8',
        '    ret',
        '    .data',
        'counter:',
        '    .quad helper',
        '',
      ].join('\n'),
      6
    );
    expect(result.nodes.find((n) => n.name === 'counter')?.kind).toBe('variable');
    assertParity(
      'loop.S',
      ['    .text', 'spin:', '1:', '    subs x0, x0, #1', '    b.ne 1b', '    ret', ''].join('\n'),
      2
    );
  });

  it('SASS: label-prefixed and predicated BRA', () => {
    const result = assertParity(
      'hello.sass',
      ['// store 3 * tid.x', 'start: S2R R0, SR_TID.X | stall=1', '    @P0 BRA start', '    @!UP1 BRA start', 'end_a: BRA end_a', '    EXIT', ''].join('\n'),
      3
    );
    expect(
      result.unresolvedReferences.filter((r) => r.referenceKind === 'references').map((r) => r.referenceName).sort()
    ).toEqual(['end_a', 'start', 'start']);
  });

  it('sections, late exports, extern dedup, and first-occurrence columns', () => {
    const result = assertParity(
      'late.asm',
      [
        'main:',
        '    call helper@PLT',
        '    call helper+8',
        '    jmp short .out',
        '.out:',
        '    ret',
        'helper:',
        '    ret',
        'global main:function, helper',
        'extern foobar, foo, foobar, extern',
        'section .data',
        'table: dq main, helper',
        'segment .bss',
        'scratch: resb 64',
        '.rodata',
        'text_msg: db "x", 0',
        '',
      ].join('\n'),
      8
    );
    expect(result.nodes.find((n) => n.name === 'main')?.isExported).toBe(true);
    expect(result.nodes.filter((n) => n.name === 'foobar')).toHaveLength(1);
    // `foo`'s column is its first occurrence — inside `foobar`.
    const foo = result.nodes.find((n) => n.name === 'foo')!;
    const foobar = result.nodes.find((n) => n.name === 'foobar')!;
    expect(foo.startColumn).toBe(foobar.startColumn);
    expect(result.nodes.find((n) => n.name === 'table')?.kind).toBe('variable');
    expect(result.nodes.find((n) => n.name === 'scratch')?.kind).toBe('variable');
  });

  it('alias-label chains, blank runs, and %% macro locals', () => {
    const aliases = [
      ...Array.from({ length: 50 }, (_, i) => `alias${i}:`),
      '',
      '',
      '    db 0',
      'code_alias:',
      '',
      '    ret',
      '%%macro_local:',
      '    call code_alias',
      '',
    ].join('\n');
    const result = assertParity('aliases.asm', aliases, 52);
    expect(result.nodes.filter((n) => n.kind === 'variable')).toHaveLength(50);
    expect(result.nodes.find((n) => n.name === 'code_alias')?.kind).toBe('function');
  });

  it('a generated file of some thousand labels, locals, and calls', () => {
    const parts = ['section .text', 'global thing0', ''];
    for (let i = 0; i < 2000; i++) {
      parts.push(`thing${i}:`, `    call thing${i ? i - 1 : 0}`, `    jmp .done${i}`, `.done${i}:`, '    ret', '');
    }
    parts.push('section .rodata', 'table:', '    dq thing0, thing1999', '');
    const result = assertParity('big.asm', parts.join('\n'), 4000);
    expect(result.nodes.find((n) => n.qualifiedName === 'thing1999.done1999')?.kind).toBe('function');
    // The raw (parse-worker) path decodes to the same result.
    process.env.CODEGRAPH_KERNEL_LANGS = 'all';
    const raw = tryKernelExtractRaw('big.asm', parts.join('\n'), 'asm');
    expect(raw).not.toBeNull();
    const decoded = decodeExtractBuffers(raw!.buffers as Parameters<typeof decodeExtractBuffers>[0], 'big.asm', 'asm');
    expect(ordered(decoded)).toEqual(ordered(result));
  });

  it('a constant signature cut inside a surrogate pair stores U+FFFD (documented difference)', () => {
    // The reference's `trimmed.slice(0, 200)` ends in a lone high surrogate,
    // which no UTF-8 arena can hold and the database stores as U+FFFD; the
    // kernel stores U+FFFD directly. The stored row is the reference's; the
    // decoded signature differs in that one unit, and only there.
    const source = `%define PAD ${'a'.repeat(187)}😀 tail\nmain:\n    ret\n`;
    process.env.CODEGRAPH_KERNEL_LANGS = 'all';
    delete process.env.CODEGRAPH_KERNEL;
    const viaKernel = tryKernelExtract('pad.asm', source, 'asm')!;
    process.env.CODEGRAPH_KERNEL = '0';
    const viaReference = extractFromSource('pad.asm', source, 'asm');
    delete process.env.CODEGRAPH_KERNEL;
    const kernelSig = viaKernel.nodes.find((n) => n.name === 'PAD')?.signature ?? '';
    const referenceSig = viaReference.nodes.find((n) => n.name === 'PAD')?.signature ?? '';
    expect(referenceSig.charCodeAt(199)).toBe(0xd83d);
    expect(kernelSig.endsWith('�')).toBe(true);
    expect(kernelSig.slice(0, 199)).toBe(referenceSig.slice(0, 199));
    const normalize = (r: ExtractionResult) => {
      const o = ordered(r);
      o.nodes = o.nodes.map((n) => n.replace(/\\ud83d|�/g, '�'));
      return o;
    };
    expect(normalize(viaKernel)).toEqual(normalize(viaReference));
  });

  it('is routed by default; CODEGRAPH_KERNEL=0 and an older binary are the reference', () => {
    const kernel = getKernel();
    expect(kernel).not.toBeNull();
    expect(kernel!.contractInfo().languages).toContain('asm');
    expect(kernel!.grammarInfo('asm')).toBeNull();
    const calls: string[] = [];
    const extractFile = kernel!.extractFile.bind(kernel);
    kernel!.extractFile = ((filePath: string, content: string, language: string, budget?: number, asWritten?: string) => {
      calls.push(language);
      return extractFile(filePath, content, language, budget, asWritten);
    }) as typeof kernel.extractFile;
    try {
      // The kill switch: the reference path, and the kernel is never called,
      // even with every language named.
      process.env.CODEGRAPH_KERNEL = '0';
      process.env.CODEGRAPH_KERNEL_LANGS = 'all';
      expect(kernelRoutes('asm')).toBe(false);
      const reference = ordered(extractFromSource('boot.asm', NASM, 'asm'));
      expect(calls).toEqual([]);

      // A clean environment: asm routes by default and the result is the
      // reference's, on the decoded path and the raw one.
      delete process.env.CODEGRAPH_KERNEL;
      delete process.env.CODEGRAPH_KERNEL_LANGS;
      expect(kernelRoutes('asm')).toBe(true);
      expect(ordered(extractFromSource('boot.asm', NASM, 'asm'))).toEqual(reference);
      expect(calls).toEqual(['asm']);
      expect(tryKernelExtractRaw('boot.asm', NASM, 'asm')).not.toBeNull();

      // Routed by name, and not routed when another language replaces it.
      process.env.CODEGRAPH_KERNEL_LANGS = 'asm';
      expect(kernelRoutes('asm')).toBe(true);
      process.env.CODEGRAPH_KERNEL_LANGS = 'typescript';
      expect(kernelRoutes('asm')).toBe(false);
      calls.length = 0;
      expect(ordered(extractFromSource('boot.asm', NASM, 'asm'))).toEqual(reference);
      expect(calls).toEqual([]);
      delete process.env.CODEGRAPH_KERNEL_LANGS;
    } finally {
      kernel!.extractFile = extractFile;
    }

    // A binary built before the walker lists no `asm`: no route, no raw
    // path, and extractFromSource gives the reference's result.
    const mod = kernel as unknown as { contractInfo: () => Record<string, unknown> };
    const original = mod.contractInfo;
    try {
      mod.contractInfo = () => {
        const info = original.call(mod);
        info.languages = (info.languages as string[]).filter((l) => l !== 'asm');
        return info;
      };
      resetKernelForTests();
      expect(getKernel()).not.toBeNull();
      expect(kernelRoutes('asm')).toBe(false);
      expect(tryKernelExtract('boot.asm', NASM, 'asm')).toBeNull();
      expect(tryKernelExtractRaw('boot.asm', NASM, 'asm')).toBeNull();
      process.env.CODEGRAPH_KERNEL = '0';
      const reference = ordered(extractFromSource('boot.asm', NASM, 'asm'));
      delete process.env.CODEGRAPH_KERNEL;
      expect(ordered(extractFromSource('boot.asm', NASM, 'asm'))).toEqual(reference);
    } finally {
      mod.contractInfo = original;
      resetKernelForTests();
    }
  });
});
