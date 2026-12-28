/**
 * Assembly (.asm/.s/.S/.sass + assembly .inc) Extraction Tests
 *
 * Assembly is read by a standalone line extractor (asm-extractor.ts), not a
 * tree-sitter grammar: no single grammar covers NASM x86-64, AMD GCN/RDNA,
 * AArch64 GAS, and NVIDIA SASS. The contract pinned here:
 * - code labels are functions, data labels are variables (section context,
 *   or a data directive under the label — the `dos_header:` shape);
 * - local labels are minted qualified by their parent global, and branch
 *   targets naming a local use the qualified form;
 * - call targets are `calls` references, branch targets are `references`;
 * - instructions/registers/ordinary operands are opaque (mint nothing);
 * - `.inc` is decided by content, PHP tag → Pascal → assembly → PHP, so
 *   Pascal/PHP resolution is unchanged and an explicit mapping still wins;
 * - macro definitions are constants with a `macro` decorator, and macro
 *   invocation sites mint no reference (v1 gap, pinned so it is visible).
 */

import { describe, it, expect, afterEach } from 'vitest';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import { CodeGraph } from '../src';
import { extractFromSource } from '../src/extraction';
import {
  detectLanguage,
  isLanguageSupported,
  isSourceFile,
  getSupportedLanguages,
  getLanguageDisplayName,
} from '../src/extraction/grammars';

describe('Assembly Language Detection', () => {
  it('detects .asm/.s/.S/.sass as asm', () => {
    expect(detectLanguage('boot.asm')).toBe('asm');
    expect(detectLanguage('kernels/argmax.s')).toBe('asm');
    // The extension lookup lowercases, so AArch64 `.S` rides `'.s'`.
    expect(detectLanguage('arm64/main.S')).toBe('asm');
    expect(detectLanguage('sm37/hello.sass')).toBe('asm');
  });

  it('reports asm as a supported source language', () => {
    expect(isLanguageSupported('asm')).toBe(true);
    expect(isSourceFile('boot.asm')).toBe(true);
    expect(isSourceFile('kernels/argmax.s')).toBe(true);
    expect(getSupportedLanguages()).toContain('asm');
    expect(getLanguageDisplayName('asm')).toBe('Assembly');
  });

  it('decides .inc by content: PHP tag, then Pascal, then assembly, then PHP', () => {
    // Assembly shapes, no PHP tag, no Pascal signal.
    expect(detectLanguage('constants.inc', '%define STACK 0x1000\n; comment\nfoo equ 1\nmov eax, 1\n')).toBe('asm');
    expect(detectLanguage('k.inc', 'amd_argmax_code:\n    S_CBRANCH SOPP_CBRANCH_SCC1, .noidx\n')).toBe('asm');
    expect(detectLanguage('c.inc', '.equ FOO, 1\n.equ BAR, 2\n')).toBe('asm');
    expect(detectLanguage('t.inc', 'msg_hello:\n    db "hello", 0\n')).toBe('asm');
    // Two labels and nothing else is still assembly-shaped enough.
    expect(detectLanguage('f.inc', 'foo:\n    ret\n.bar:\n    jmp .bar\n')).toBe('asm');

    // A PHP open tag anywhere keeps it PHP, even over assembly text.
    expect(detectLanguage('page.inc', '<?php\nfunction mymodule_help() {}\n')).toBe('php');
    expect(detectLanguage('page.inc', '<div><?= $title ?></div>\n%define X 1\n')).toBe('php');

    // Pascal resolution is unchanged: checked before assembly.
    expect(detectLanguage('defs.inc', '{$IFDEF WIN32}\n{$DEFINE X}\n{$ENDIF}\n')).toBe('pascal');
    expect(detectLanguage('r.inc', 'procedure Foo;\nbegin\nend;\n')).toBe('pascal');
    expect(detectLanguage('u.inc', 'unit Foo;\ninterface\nimplementation\nend.\n')).toBe('pascal');

    // Neither: the PHP fallback, extracting nothing, as before. A lone
    // label is not enough to claim a file for assembly.
    expect(detectLanguage('tbl.inc', '#define X 1\n#define Y 2\nconst int z = 3;\n')).toBe('php');
    expect(detectLanguage('tbl.inc', 'extern int foo;\nextern int bar;\n')).toBe('php');
    expect(detectLanguage('f.inc', 'note:\n  some prose follows\n')).toBe('php');
    expect(detectLanguage('defs.inc')).toBe('php');
    expect(detectLanguage('defs.inc', '')).toBe('php');

    // An explicit codegraph.json mapping still wins over content.
    expect(detectLanguage('k.inc', '%define X 1\n', { '.inc': 'php' })).toBe('php');
    expect(detectLanguage('k.inc', '%define X 1\n', { '.inc': 'pascal' })).toBe('pascal');
    expect(detectLanguage('page.inc', '<?php echo 1;', { '.inc': 'asm' })).toBe('asm');
  });
});

describe('Assembly Extraction (NASM)', () => {
  const code = [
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
  const result = extractFromSource('boot.asm', code);
  const byName = (name: string) => result.nodes.filter((n) => n.name === name);

  it('mints code labels as functions and data labels as variables', () => {
    expect(byName('_start')[0]?.kind).toBe('function');
    expect(byName('write_cstr')[0]?.kind).toBe('function');
    expect(byName('msg_hello')[0]?.kind).toBe('variable');
    expect(byName('handler_table')[0]?.kind).toBe('variable');
    expect(byName('buffer')[0]?.kind).toBe('variable');
    expect(result.nodes.every((n) => n.language === 'asm')).toBe(true);
  });

  it('marks global labels exported and mints extern names as imports', () => {
    expect(byName('_start')[0]?.isExported).toBe(true);
    expect(byName('_start')[0]?.visibility).toBe('public');
    expect(byName('write_cstr')[0]?.isExported).toBe(true);
    const imports = result.nodes.filter((n) => n.kind === 'import').map((n) => n.name);
    expect(imports).toContain('puts');
    expect(imports).toContain('g_ctx');
  });

  it('qualifies local labels by their parent global', () => {
    const done = byName('.done')[0];
    expect(done?.kind).toBe('function');
    expect(done?.qualifiedName).toBe('_start.done');
    const start = byName('_start')[0];
    expect(result.edges.some((e) => e.kind === 'contains' && e.source === start?.id && e.target === done?.id)).toBe(true);
    expect(byName('.out')[0]?.qualifiedName).toBe('write_cstr.out');
  });

  it('emits call targets as calls and branch targets as references', () => {
    const calls = result.unresolvedReferences.filter((r) => r.referenceKind === 'calls');
    expect(calls.map((r) => r.referenceName).sort()).toEqual(['puts', 'puts', 'write_cstr']);
    // The call inside the macro body is attributed to the macro definition.
    const say = byName('say')[0];
    expect(calls.some((r) => r.referenceName === 'puts' && r.fromNodeId === say?.id)).toBe(true);
    // `call rax` is indirect: no reference, no register node.
    expect(result.unresolvedReferences.some((r) => r.referenceName === 'rax')).toBe(false);

    const refs = result.unresolvedReferences.filter((r) => r.referenceKind === 'references');
    expect(refs.map((r) => r.referenceName)).toContain('_start.done');
    expect(refs.map((r) => r.referenceName)).toContain('write_cstr.out');
    // Data-directive operands naming labels are references.
    expect(refs.map((r) => r.referenceName)).toContain('write_cstr');
    expect(refs.map((r) => r.referenceName)).toContain('_start');
  });

  it('mints constants, macro definitions, and the include', () => {
    expect(byName('STACK_SIZE')[0]?.kind).toBe('constant');
    expect(byName('MAX_RETRIES')[0]?.kind).toBe('constant');
    expect(byName('DOUBLE')[0]?.kind).toBe('constant');
    expect(byName('DOUBLE')[0]?.decorators).toContain('macro');
    expect(byName('say')[0]?.kind).toBe('constant');
    expect(byName('say')[0]?.decorators).toContain('macro');

    const include = result.unresolvedReferences.find((r) => r.referenceKind === 'imports');
    expect(include?.referenceName).toBe('constants.inc');
    expect(byName('constants.inc')[0]?.kind).toBe('import');
  });

  it('treats a data label with no section as a variable (dos_header shape)', () => {
    const header = extractFromSource(
      'uefi_loader.asm',
      ['org 0', 'dos_header:', "    db 'MZ'", '    dd pe_header', '', 'pe_header:', "    db 'PE', 0, 0", ''].join('\n')
    );
    expect(header.nodes.find((n) => n.name === 'dos_header')?.kind).toBe('variable');
    expect(header.nodes.find((n) => n.name === 'pe_header')?.kind).toBe('variable');
    expect(header.unresolvedReferences.filter((r) => r.referenceKind === 'calls')).toEqual([]);
    expect(
      header.unresolvedReferences.some((r) => r.referenceKind === 'references' && r.referenceName === 'pe_header')
    ).toBe(true);
  });

  it('mints nothing for instructions, registers, or operands (opacity)', () => {
    const opaque = extractFromSource(
      'opaque.asm',
      [
        'section .text',
        'worker:',
        '    mov rax, [rbx + rcx * 4]',
        '    lea rsi, [rel msg_hello]',
        '    add eax, SOME_CONST',
        '    cmp byte [rdi], 0',
        '    ret',
        '',
      ].join('\n')
    );
    expect(opaque.nodes.map((n) => n.name).sort()).toEqual(['opaque.asm', 'worker']);
    expect(opaque.unresolvedReferences).toEqual([]);
  });

  it('does not mint a reference for a macro invocation (v1 gap)', () => {
    const invoked = extractFromSource(
      'invoke.asm',
      ['%macro say 1', '    call puts', '%endmacro', '', 'main:', '    say msg_hello', '    ret', ''].join('\n')
    );
    expect(invoked.unresolvedReferences.filter((r) => r.referenceName === 'say')).toEqual([]);
    expect(
      invoked.unresolvedReferences.some((r) => r.referenceKind === 'calls' && r.referenceName === 'puts')
    ).toBe(true);
  });

  it('extracts struc definitions with fields', () => {
    const struc = extractFromSource(
      'abi.inc',
      ['struc Surface', '    .pixels: resq 1', '    .width: resd 1', 'endstruc', ''].join('\n')
    );
    const surface = struc.nodes.find((n) => n.name === 'Surface');
    expect(surface?.kind).toBe('struct');
    const fields = struc.nodes.filter((n) => n.kind === 'field');
    expect(fields.map((n) => n.name).sort()).toEqual(['pixels', 'width']);
    expect(fields.every((f) => f.qualifiedName.startsWith('Surface.'))).toBe(true);
  });

  it('strips comments without eating strings', () => {
    const commented = extractFromSource(
      'c.asm',
      [
        '; call phantom_one',
        'main: ; call phantom_two',
        '    db "a;b" ; call phantom_three',
        '    call real_target ; trailing',
        '',
      ].join('\n')
    );
    expect(commented.unresolvedReferences.map((r) => r.referenceName)).toEqual(['real_target']);
  });
});

describe('Assembly Extraction (GCN / generated .inc)', () => {
  it('mints .L locals and s_cbranch references from a .s kernel', () => {
    const result = extractFromSource(
      'argmax_kernel.s',
      [
        '// kd: name=argmax',
        '  s_load_dword s6, s[0:1], 0x8',
        '.Lscan:',
        '  s_cbranch_scc1 .Lscan',
        '  s_branch .Ldone',
        '.Ldone:',
        '  s_endpgm',
        '',
      ].join('\n')
    );
    const scan = result.nodes.find((n) => n.name === '.Lscan');
    expect(scan?.kind).toBe('function');
    // No enclosing global: the file stem qualifies the local.
    expect(scan?.qualifiedName).toBe('argmax_kernel.Lscan');
    const refs = result.unresolvedReferences.filter((r) => r.referenceKind === 'references');
    expect(refs.map((r) => r.referenceName).sort()).toEqual(['argmax_kernel.Ldone', 'argmax_kernel.Lscan']);
  });

  it('reads S_CBRANCH macro form once, not its trailing GCN comment', () => {
    const result = extractFromSource(
      'argmax_kernel.inc',
      [
        'amd_argmax_code:',
        '    S_CBRANCH SOPP_CBRANCH_SCC1, .noidx ; s_cbranch_scc1 .Lnoidx',
        '.noidx:',
        '    S_BRA .noidx, PRED_PT, CTRL_ALU(5)',
        '',
      ].join('\n')
    );
    expect(result.nodes.find((n) => n.name === 'amd_argmax_code')?.kind).toBe('function');
    expect(result.nodes.find((n) => n.name === '.noidx')?.qualifiedName).toBe('amd_argmax_code.noidx');
    const refs = result.unresolvedReferences.filter((r) => r.referenceKind === 'references');
    expect(refs.map((r) => r.referenceName)).toEqual(['amd_argmax_code.noidx', 'amd_argmax_code.noidx']);
  });
});

describe('Assembly Extraction (AArch64 GAS)', () => {
  it('extracts .globl/.equ/.include, bl calls, and b.cond/cbz branches', () => {
    const result = extractFromSource(
      'main.S',
      [
        '    .include "constants.inc"',
        '    .equ PAGE_SIZE, 4096',
        '    .text',
        '    .globl _start',
        '_start:',
        '    bl helper',
        '    cbz x0, .Ldone',
        '    b.ne .Ldone',
        '.Ldone:',
        '    ret',
        'helper:',
        '    blr x8',
        '    ret',
        '    .data',
        'counter:',
        '    .quad 0',
        '',
      ].join('\n')
    );
    const start = result.nodes.find((n) => n.name === '_start');
    expect(start?.kind).toBe('function');
    expect(start?.isExported).toBe(true);
    expect(result.nodes.find((n) => n.name === 'PAGE_SIZE')?.kind).toBe('constant');
    expect(result.nodes.find((n) => n.name === 'counter')?.kind).toBe('variable');
    expect(result.nodes.find((n) => n.name === '.Ldone')?.qualifiedName).toBe('_start.Ldone');

    const calls = result.unresolvedReferences.filter((r) => r.referenceKind === 'calls');
    expect(calls.map((r) => r.referenceName)).toEqual(['helper']);
    const refs = result.unresolvedReferences.filter((r) => r.referenceKind === 'references');
    expect(refs.map((r) => r.referenceName)).toEqual(['_start.Ldone', '_start.Ldone']);
    expect(
      result.unresolvedReferences.some((r) => r.referenceKind === 'imports' && r.referenceName === 'constants.inc')
    ).toBe(true);
  });

  it('mints no node for numeric local labels', () => {
    const result = extractFromSource(
      'loop.S',
      ['    .text', 'spin:', '1:', '    subs x0, x0, #1', '    b.ne 1b', '    ret', ''].join('\n')
    );
    expect(result.nodes.map((n) => n.name).sort()).toEqual(['loop.S', 'spin']);
    expect(result.unresolvedReferences).toEqual([]);
  });
});

describe('Assembly Extraction (SASS)', () => {
  it('reads label-prefixed and predicated BRA', () => {
    const result = extractFromSource(
      'hello.sass',
      [
        '// store 3 * tid.x',
        'start: S2R R0, SR_TID.X | stall=1',
        '    @P0 BRA start',
        'end_a: BRA end_a',
        '    EXIT',
        '',
      ].join('\n')
    );
    expect(result.nodes.find((n) => n.name === 'start')?.kind).toBe('function');
    expect(result.nodes.find((n) => n.name === 'end_a')?.kind).toBe('function');
    const refs = result.unresolvedReferences.filter((r) => r.referenceKind === 'references');
    expect(refs.map((r) => r.referenceName).sort()).toEqual(['end_a', 'start']);
    expect(result.unresolvedReferences.filter((r) => r.referenceKind === 'calls')).toEqual([]);
  });
});

describe('Assembly Indexing (real SQLite, temp dir)', () => {
  let dir: string | undefined;
  let cg: CodeGraph | undefined;

  afterEach(() => {
    cg?.destroy();
    cg = undefined;
    if (dir && fs.existsSync(dir)) {
      fs.rmSync(dir, { recursive: true, force: true });
    }
    dir = undefined;
  });

  it('indexes .asm/.inc files, resolves callers, and links includes', async () => {
    dir = fs.mkdtempSync(path.join(os.tmpdir(), 'codegraph-asm-test-'));
    fs.writeFileSync(
      path.join(dir, 'constants.inc'),
      ['%define STACK_SIZE 0x1000', '', 'shared_helper:', '    ret', ''].join('\n')
    );
    fs.writeFileSync(
      path.join(dir, 'boot.asm'),
      [
        '%include "constants.inc"',
        '',
        'section .text',
        'global _start',
        '',
        '_start:',
        '    call write_cstr',
        '    call shared_helper',
        '    ret',
        '',
        'write_cstr:',
        '    ret',
        '',
      ].join('\n')
    );
    // A duplicate definition in another file: the same-file one must win
    // for boot.asm's call.
    fs.writeFileSync(path.join(dir, 'other.asm'), ['write_cstr:', '    ret', ''].join('\n'));

    cg = CodeGraph.initSync(dir);
    await cg.indexAll();
    cg.resolveReferences();

    const bootNodes = cg.getNodesInFile('boot.asm');
    expect(bootNodes.length).toBeGreaterThan(0);
    expect(bootNodes.every((n) => n.language === 'asm')).toBe(true);
    expect(cg.getFiles().find((f) => f.path === 'constants.inc')?.language).toBe('asm');

    const writeCstr = bootNodes.find((n) => n.kind === 'function' && n.name === 'write_cstr');
    expect(writeCstr).toBeDefined();
    expect(cg.getCallers(writeCstr!.id).map((c) => c.node.name)).toContain('_start');

    const incNodes = cg.getNodesInFile('constants.inc');
    const shared = incNodes.find((n) => n.kind === 'function' && n.name === 'shared_helper');
    expect(shared).toBeDefined();
    expect(cg.getCallers(shared!.id).map((c) => c.node.name)).toContain('_start');

    // The %include resolves file→file: boot.asm depends on constants.inc.
    const dependents = cg.getFileDependents('constants.inc');
    expect(dependents).toContain('boot.asm');
  });
});
