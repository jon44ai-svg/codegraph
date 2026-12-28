import { Node, Edge, ExtractionResult, ExtractionError, UnresolvedReference, NodeKind } from '../types';
import { NodeIdAllocator } from './tree-sitter-helpers';

/**
 * Standalone line extractor for assembly (`.asm`, `.s`/`.S`, `.sass`, and
 * `.inc` files whose content is assembly — see `looksLikeAsmInclude` in
 * grammars.ts).
 *
 * Why not a tree-sitter grammar, when Rattle (`.rt`) has one? No single
 * grammar covers the dialects one `asm` language id has to read here: NASM
 * x86-64 (the bulk, including generated kernel bodies written as NASM
 * macros), AMD GCN/RDNA, AArch64 GAS, and NVIDIA SASS. The available NASM
 * grammar (exercism/tree-sitter-x86-64-assembly, pinned for a possible
 * phase-2 kernel walker) ships no prebuilt wasm, so acquiring one means a
 * ~128 MB toolchain download or executing a freshly cloned grammar's build;
 * and it would still error-recover through every GCN/SASS/AArch64 file. The
 * symbols worth indexing in asm are line-shaped — `label:`, `.local:`,
 * mnemonic + named target, include/constant/global/extern directives — so
 * this follows the Dfm/Liquid precedent: a table-driven line extractor, no
 * grammar, no wasm. Dialect differences are confined to comment syntax and
 * the mnemonic tables below.
 *
 * Extracted:
 * - Global labels as `function` (code section) or `variable` (data/bss/
 *   rodata section, or a data directive as the first thing under the label —
 *   a PE header's `dos_header:` followed by `db 'MZ'` is data, not a
 *   function). `global`/`.globl` marks the matching label exported.
 * - Local labels (`.done:`, `.Lscan:`) as `function` (or `variable` in a
 *   data context), name as written, qualified by the enclosing global
 *   (`write_cstr.done`); with no enclosing global (GCN kernels have only
 *   `.L*` labels) the file stem qualifies them. Branch/call targets naming
 *   a local use the qualified form, so `.done` never resolves across
 *   functions by bare name.
 * - `call`/`bl` targets as `calls` references; branch targets
 *   (`jmp`/`jcc`/`loop*`, `s_branch*`/`s_cbranch*`, the generated-macro
 *   forms `S_CBRANCH op, target` and `S_BRA target`, SASS `BRA` with an
 *   optional `@P<n>` predicate, AArch64 `b`/`b.cond`/`cbz` family) as
 *   `references` — a conditional jump to `.done` is flow, not a call, and
 *   marking it one would inflate every callers list. Register/indirect
 *   targets (`call rax`, `blr x8`, `jmp $`) mint nothing.
 * - `%include "path"` / `.include "path"` as an `import` node plus an
 *   `imports` reference naming the path (resolved file→file like a C
 *   `#include`; see import-resolver.ts).
 * - Constants: `name equ …`, `%define`/`%assign`/`%xdefine`/`%idefine`/
 *   `%defstr`, GAS `.equ`/`.set`. A function-like `%define F(x) …` and
 *   `%macro`/`.macro` definitions are `constant` with a `macro` decorator.
 *   Macro *invocation* sites mint no reference in v1: an unknown mnemonic
 *   is indistinguishable from an instruction, and only same-file macro
 *   names could be trusted — a known gap, so flows hidden behind a macro
 *   (`say msg` → `call puts` inside the macro body) show at the macro
 *   definition, not the invocation.
 * - `extern`/`.extern` names as `import` nodes (the cross-file glue a
 *   call resolves to when no definition is in the repo).
 * - `struc Name` … `endstruc` as `struct` with `field` members.
 * - Data-directive operands that are bare labels (`dq handler`,
 *   `dd pe_header`) as `references`.
 *
 * Opaque by design: instructions, registers, and ordinary operands mint
 * nothing. A name inside an instruction operand is not a symbol unless a
 * rule above claims it. Numeric local labels (`1:` … `b.ne 2f`) mint no
 * node — a node named `1` would poison search — and their branch sites
 * mint no reference. `%%macro-local` labels likewise mint nothing.
 *
 * References are attributed to the nearest preceding global label (or the
 * macro definition whose body they sit in, or the file), so callers read
 * as functions rather than the local label a call happens to follow.
 */

/** A bare label name: NASM allows `.`/`$`/`?` inside (`bake_moe.shared`). */
const IDENT = String.raw`[A-Za-z_$?][\w$?.]*`;
const GLOBAL_LABEL_RE = new RegExp(String.raw`^([ \t]*)(${IDENT}):`);
const LOCAL_LABEL_RE = /^([ \t]*)(\.[A-Za-z_][\w$.]*):/;
const NUMERIC_LABEL_RE = /^[ \t]*\d+:/;

/** Registers and register-shaped words that are never a call/branch target. */
const REGISTERS = new Set(
  (
    'rax rbx rcx rdx rsi rdi rbp rsp rip eax ebx ecx edx esi edi ebp esp ax bx cx dx si di bp sp ' +
    'al ah bl bh cl ch dl dh sil dil bpl spl r8 r9 r10 r11 r12 r13 r14 r15 ' +
    'r8d r9d r10d r11d r12d r13d r14d r15d r8w r9w r10w r11w r12w r13w r14w r15w ' +
    'r8b r9b r10b r11b r12b r13b r14b r15b cs ds es fs gs ss ' +
    'sp lr pc xzr wzr fp ip sl sb vcc scc exec m0 rz pt upt'
  ).split(' ')
);
const REGISTER_RE =
  /^(?:[xwbqds](?:[0-9]|[12][0-9]|30)|[sv][0-9]{1,3}|r[0-9]{1,3}|ur[0-9]{1,3}|p[0-9]{1,2}|up[0-9]{1,2}|[xyz]mm[0-9]{1,2}|k[0-7]|mm[0-7]|st[0-7]?|cr[0-9]{1,2}|dr[0-9]{1,2})$/i;

/** Operand prefixes that precede the real target (`call qword [..]`, `jmp short .done`). */
const OPERAND_PREFIX_RE = /^(?:near|far|short|qword|dword|word|byte|ptr|rel)\s+/i;

/** x86 conditional jumps (jmp itself and loop* are handled beside this set). */
const X86_JCC = new Set(
  'ja jae jb jbe jc je jg jge jl jle jna jnae jnb jnbe jnc jne jng jnge jnl jnle jno jnp jns jnz jo jp jpe jpo js jz jcxz jecxz jrcxz'.split(' ')
);

/** Data directives whose bare-label operands are references. */
const DATA_DIRECTIVES = new Set(
  'db dw dd dq dt do dy dz .byte .word .short .hword .long .int .quad .xword .value .2byte .4byte .8byte'.split(' ')
);
/** Reserve directives: data context, but their operand is a size, not a label. */
const RESERVE_DIRECTIVES = new Set('resb resw resd resq rest reso resy resz .space .skip .zero .comm .lcomm'.split(' '));

type SectionKind = 'code' | 'data' | 'unknown';

interface LabelNode {
  node: Node;
  /** True for a global label; locals end at the next label of either kind. */
  global: boolean;
}

export class AsmExtractor {
  private filePath: string;
  private source: string;
  private nodes: Node[] = [];
  private edges: Edge[] = [];
  private unresolvedReferences: UnresolvedReference[] = [];
  private errors: ExtractionError[] = [];
  private nodeIds = new NodeIdAllocator();

  constructor(filePath: string, source: string) {
    this.filePath = filePath;
    this.source = source;
  }

  extract(): ExtractionResult {
    const startTime = Date.now();
    try {
      this.parse();
    } catch (error) {
      this.errors.push({
        message: `Assembly extraction error: ${error instanceof Error ? error.message : String(error)}`,
        severity: 'error',
        code: 'parse_error',
      });
    }
    return {
      nodes: this.nodes,
      edges: this.edges,
      unresolvedReferences: this.unresolvedReferences,
      errors: this.errors,
      durationMs: Date.now() - startTime,
    };
  }

  private addNode(
    kind: NodeKind,
    name: string,
    qualifiedName: string,
    lineNum: number,
    column: number,
    lineLength: number,
    extra?: Partial<Node>
  ): Node {
    const node: Node = {
      id: this.nodeIds.generate(this.filePath, kind, qualifiedName, lineNum, column),
      kind,
      name,
      qualifiedName,
      filePath: this.filePath,
      language: 'asm',
      startLine: lineNum,
      endLine: lineNum,
      startColumn: column,
      endColumn: lineLength,
      visibility: 'private',
      updatedAt: Date.now(),
      ...extra,
    };
    this.nodes.push(node);
    return node;
  }

  private contains(parent: Node, child: Node): void {
    this.edges.push({ source: parent.id, target: child.id, kind: 'contains' });
  }

  private addRef(from: Node, referenceName: string, kind: 'calls' | 'references' | 'imports', lineNum: number, column: number): void {
    this.unresolvedReferences.push({
      fromNodeId: from.id,
      referenceName,
      referenceKind: kind,
      line: lineNum,
      column,
      filePath: this.filePath,
      language: 'asm',
    });
  }

  /**
   * One code-only view of a line: `;` and `//` comments and `/* … *​/`
   * block comments (state carried across lines) removed, string/char
   * literals kept whole so a `;` inside `db 'a;b'` starts no comment.
   * Generated `.inc` kernel bodies carry the original GCN text in trailing
   * comments (`S_CBRANCH … ; s_cbranch_scc1 .Lnoidx`); stripping is what
   * keeps those from double-counting.
   */
  private stripComments(lines: string[]): string[] {
    const out: string[] = [];
    let inBlock = false;
    let inNasmComment = false; // %comment … %endcomment
    for (const raw of lines) {
      if (inNasmComment) {
        if (/^\s*%endcomment\b/i.test(raw)) inNasmComment = false;
        out.push('');
        continue;
      }
      if (/^\s*%comment\b/i.test(raw)) {
        inNasmComment = true;
        out.push('');
        continue;
      }
      let code = '';
      let quote: string | null = null;
      for (let i = 0; i < raw.length; i++) {
        const ch = raw[i]!;
        const next = raw[i + 1] ?? '';
        if (inBlock) {
          if (ch === '*' && next === '/') {
            inBlock = false;
            i++;
          }
          continue;
        }
        if (quote) {
          code += ch;
          if (ch === '\\' && quote !== "'" && next) {
            code += next;
            i++;
          } else if (ch === quote) {
            quote = null;
          }
          continue;
        }
        if (ch === "'" || ch === '"' || ch === '`') {
          quote = ch;
          code += ch;
          continue;
        }
        if (ch === '/' && next === '*') {
          inBlock = true;
          i++;
          continue;
        }
        if (ch === ';' || (ch === '/' && next === '/')) break;
        code += ch;
      }
      out.push(code);
    }
    return out;
  }

  /** The mnemonic + operand text of a line, after any label/predicate prefix. */
  private static instructionOf(code: string): { mnemonic: string; operands: string; column: number } | null {
    let rest = code;
    // A label prefix (`end_a: BRA end_a`, `.p: jmp kfd_putu`) precedes the
    // instruction on the same line; the label itself is minted separately.
    const label = rest.match(new RegExp(String.raw`^[ \t]*(?:${IDENT}|\.[A-Za-z_][\w$.]*|\d+):[ \t]*`));
    if (label) rest = rest.slice(label[0].length);
    // A SASS predicate (`@P0 BRA x`, `@!P2 BRA x`, `@UP0 …`).
    const predicate = rest.match(/^[ \t]*@!?U?P\d+[ \t]+/i);
    if (predicate) rest = rest.slice(predicate[0].length);
    const m = rest.match(/^([ \t]*)([A-Za-z_%.][\w$.]*)(?:[ \t]+(.*))?$/);
    if (!m) return null;
    return {
      mnemonic: m[2]!,
      operands: (m[3] ?? '').trim(),
      column: code.length - rest.length + m[1]!.length,
    };
  }

  /** Operands split on top-level commas (brackets/parens/strings nest). */
  private static splitOperands(operands: string): string[] {
    const parts: string[] = [];
    let depth = 0;
    let quote: string | null = null;
    let current = '';
    for (const ch of operands) {
      if (quote) {
        current += ch;
        if (ch === quote) quote = null;
        continue;
      }
      if (ch === "'" || ch === '"' || ch === '`') quote = ch;
      else if (ch === '[' || ch === '(' || ch === '{') depth++;
      else if (ch === ']' || ch === ')' || ch === '}') depth = Math.max(0, depth - 1);
      else if (ch === ',' && depth === 0) {
        parts.push(current.trim());
        current = '';
        continue;
      }
      current += ch;
    }
    if (current.trim()) parts.push(current.trim());
    return parts;
  }

  /**
   * The named target of an operand, or null when it names no label:
   * registers, memory (`[label]`, `qword [rel label]`), `$`, numbers, and
   * computed forms mint nothing. `label+8` / `foo@PLT` name their label.
   */
  private static namedTarget(operand: string): string | null {
    let tok = operand.trim();
    while (OPERAND_PREFIX_RE.test(tok)) tok = tok.replace(OPERAND_PREFIX_RE, '').trim();
    tok = tok.split(/[ \t]/)[0] ?? '';
    tok = tok.replace(/@(?:PLT|GOTPCREL|GOT|TLSGD|TPOFF)$/i, '');
    const local = tok.match(/^(\.[A-Za-z_][\w$.]*?)(?:[+-].*)?$/);
    if (local) return local[1]!;
    const named = tok.match(new RegExp(String.raw`^(${IDENT})(?:[+-].*)?$`));
    if (!named) return null;
    const name = named[1]!;
    if (REGISTERS.has(name.toLowerCase()) || REGISTER_RE.test(name)) return null;
    return name;
  }

  private parse(): void {
    const rawLines = this.source.split('\n');
    const lines = this.stripComments(rawLines);
    const fileStem = (this.filePath.split('/').pop() ?? this.filePath).replace(/\.[^.]*$/, '');

    const fileNode = this.addNode('file', this.filePath.split('/').pop() || this.filePath, this.filePath, 1, 0, rawLines[0]?.length ?? 0);
    fileNode.endLine = rawLines.length;
    delete fileNode.visibility;

    let section: SectionKind = 'unknown';
    let currentGlobal: Node | null = null;
    let currentGlobalName: string | null = null;
    let macroNode: Node | null = null; // inside %macro/.macro … %endmacro/.endm
    let strucNode: Node | null = null;
    const labels: LabelNode[] = [];
    const exported = new Set<string>();
    const externSeen = new Set<string>();

    const scope = (): Node => macroNode ?? currentGlobal ?? fileNode;
    const qualifyLocal = (local: string): string =>
      `${currentGlobalName ?? fileStem}.${local.slice(1)}`;

    /** Data context for a label: its section, or a data directive right under it. */
    const labelKind = (lineIdx: number, sameLineRest: string): 'function' | 'variable' => {
      const sec: SectionKind = section;
      const first = AsmExtractor.instructionOf(sameLineRest);
      if (first && (DATA_DIRECTIVES.has(first.mnemonic.toLowerCase()) || RESERVE_DIRECTIVES.has(first.mnemonic.toLowerCase()))) {
        return 'variable';
      }
      if (sec === 'data') return 'variable';
      if (sec === 'code' && first) return 'function';
      // No section yet (or a bare label in a code section): the first real
      // line under the label decides — `dos_header:` then `db 'MZ'` is
      // data even though no section directive precedes it.
      for (let j = lineIdx + 1; j < lines.length; j++) {
        const code = lines[j]!.trim();
        if (!code) continue;
        if (/^(?:align|%ifdef|%ifndef|%if\b|%else|%endif|%rep|%endrep)/i.test(code)) continue;
        if (GLOBAL_LABEL_RE.test(lines[j]!) || LOCAL_LABEL_RE.test(lines[j]!)) {
          // An alias label: what follows it is what this label names too,
          // unless it carries its own instruction (`alias: db 0`).
          const rest = lines[j]!.replace(new RegExp(String.raw`^[ \t]*(?:${IDENT}|\.[A-Za-z_][\w$.]*):`), '');
          if (!rest.trim()) continue;
          const insn = AsmExtractor.instructionOf(lines[j]!);
          return insn && (DATA_DIRECTIVES.has(insn.mnemonic.toLowerCase()) || RESERVE_DIRECTIVES.has(insn.mnemonic.toLowerCase()))
            ? 'variable'
            : 'function';
        }
        const insn = AsmExtractor.instructionOf(lines[j]!);
        if (!insn) return 'function';
        const mn = insn.mnemonic.toLowerCase();
        if (DATA_DIRECTIVES.has(mn) || RESERVE_DIRECTIVES.has(mn)) return 'variable';
        return 'function';
      }
      return 'function';
    };

    for (let i = 0; i < lines.length; i++) {
      const code = lines[i]!;
      const lineNum = i + 1;
      const trimmed = code.trim();
      if (!trimmed) continue;

      // --- section tracking -------------------------------------------------
      const sectionMatch =
        trimmed.match(/^(?:section|segment)[ \t]+([.\w$]+)/i) ??
        trimmed.match(/^\.section[ \t]+([.\w$]+)/i) ??
        trimmed.match(/^(\.(?:text|data|bss|rodata|rdata))\b/i);
      if (sectionMatch) {
        const name = sectionMatch[1]!.toLowerCase();
        if (/(?:^|\.)(?:text|code|init|boot)/.test(name) || name.includes('text')) section = 'code';
        else if (/(?:data|bss|rodata|rdata|note|comment)/.test(name)) section = 'data';
        else section = 'unknown';
        continue;
      }

      // --- include ----------------------------------------------------------
      const include = trimmed.match(/^(?:%include|\.include)[ \t]+["']([^"']+)["']/i);
      if (include) {
        const path = include[1]!;
        const node = this.addNode('import', path, path, lineNum, code.indexOf(trimmed), code.length, {
          signature: trimmed,
        });
        this.contains(fileNode, node);
        this.addRef(fileNode, path, 'imports', lineNum, code.indexOf(path));
        continue;
      }

      // --- macro definition -------------------------------------------------
      const macroDef =
        trimmed.match(new RegExp(String.raw`^%(?:i?macro)[ \t]+(${IDENT})`, 'i')) ??
        trimmed.match(new RegExp(String.raw`^\.macro[ \t]+(${IDENT})`, 'i'));
      if (macroDef) {
        const node = this.addNode('constant', macroDef[1]!, macroDef[1]!, lineNum, code.indexOf(macroDef[1]!), code.length, {
          signature: trimmed,
          decorators: ['macro'],
        });
        this.contains(fileNode, node);
        macroNode = node;
        continue;
      }
      if (/^%(?:endmacro|endm)\b/i.test(trimmed) || /^\.endm\b/i.test(trimmed)) {
        if (macroNode) macroNode.endLine = lineNum;
        macroNode = null;
        continue;
      }

      // --- struc ------------------------------------------------------------
      const strucDef = trimmed.match(new RegExp(String.raw`^%?struc[ \t]+(${IDENT})`, 'i'));
      if (strucDef && !macroNode) {
        const node = this.addNode('struct', strucDef[1]!, strucDef[1]!, lineNum, code.indexOf(strucDef[1]!), code.length, {
          signature: trimmed,
        });
        this.contains(fileNode, node);
        strucNode = node;
        continue;
      }
      if (/^%?endstruc\b/i.test(trimmed)) {
        if (strucNode) strucNode.endLine = lineNum;
        strucNode = null;
        continue;
      }

      // --- constants --------------------------------------------------------
      const pctDefine = trimmed.match(
        new RegExp(String.raw`^%(define|assign|xdefine|idefine|defstr)[ \t]+(${IDENT})(\([^)]*\))?`, 'i')
      );
      if (pctDefine) {
        const isMacro = !!pctDefine[3];
        const node = this.addNode('constant', pctDefine[2]!, pctDefine[2]!, lineNum, code.indexOf(pctDefine[2]!), code.length, {
          signature: trimmed.slice(0, 200),
          ...(isMacro ? { decorators: ['macro'] } : {}),
        });
        this.contains(fileNode, node);
        continue;
      }
      const gasEqu = trimmed.match(new RegExp(String.raw`^\.(?:equ|set)[ \t]+(${IDENT})`, 'i'));
      if (gasEqu) {
        const node = this.addNode('constant', gasEqu[1]!, gasEqu[1]!, lineNum, code.indexOf(gasEqu[1]!), code.length, {
          signature: trimmed.slice(0, 200),
        });
        this.contains(fileNode, node);
        continue;
      }
      const equ = trimmed.match(new RegExp(String.raw`^(${IDENT})[ \t]+equ\b`, 'i'));
      if (equ && !strucNode) {
        const node = this.addNode('constant', equ[1]!, equ[1]!, lineNum, code.indexOf(equ[1]!), code.length, {
          signature: trimmed.slice(0, 200),
        });
        this.contains(fileNode, node);
        continue;
      }

      // --- global / extern --------------------------------------------------
      const globalDecl = trimmed.match(/^(?:global|\.globl|\.global)[ \t]+(.+)$/i);
      if (globalDecl) {
        for (const part of globalDecl[1]!.split(/[,\s]+/)) {
          const name = part.split(':')[0]!; // NASM `global foo:function`
          if (new RegExp(String.raw`^${IDENT}$`).test(name)) exported.add(name);
        }
        continue;
      }
      const externDecl = trimmed.match(/^(?:extern|\.extern)[ \t]+(.+)$/i);
      if (externDecl) {
        for (const part of externDecl[1]!.split(/[,\s]+/)) {
          const name = part.split(':')[0]!;
          if (!new RegExp(String.raw`^${IDENT}$`).test(name) || externSeen.has(name)) continue;
          externSeen.add(name);
          const node = this.addNode('import', name, name, lineNum, code.indexOf(name), code.length, {
            signature: `extern ${name}`,
            visibility: 'public',
          });
          this.contains(fileNode, node);
        }
        continue;
      }

      // --- labels -----------------------------------------------------------
      // A `%%local` macro label mints nothing (its name is expansion-local).
      if (/^[ \t]*%%/.test(code)) {
        // fall through: an instruction may follow the label on the same line
      } else {
        const local = code.match(LOCAL_LABEL_RE);
        const global = local ? null : code.match(GLOBAL_LABEL_RE);
        if (local || global) {
          const name = (local ?? global)![2]!;
          const column = (local ?? global)![1]!.length;
          const rest = code.slice((local ?? global)![0].length);
          if (strucNode && local) {
            const field = this.addNode('field', name.slice(1), `${strucNode.name}.${name.slice(1)}`, lineNum, column, code.length, {
              signature: trimmed,
            });
            this.contains(strucNode, field);
          } else if (local) {
            const kind = labelKind(i, rest);
            const node = this.addNode(kind, name, qualifyLocal(name), lineNum, column, code.length, {
              signature: trimmed,
            });
            this.contains(currentGlobal ?? fileNode, node);
            labels.push({ node, global: false });
          } else {
            const kind = labelKind(i, rest);
            const node = this.addNode(kind, name, name, lineNum, column, code.length, {
              signature: trimmed,
            });
            this.contains(fileNode, node);
            labels.push({ node, global: true });
            currentGlobal = node;
            currentGlobalName = name;
          }
          if (!rest.trim()) continue;
          // else: an instruction shares the line; read it below.
        } else if (NUMERIC_LABEL_RE.test(code)) {
          const rest = code.replace(/^[ \t]*\d+:/, '');
          if (!rest.trim()) continue;
        }
      }

      // --- instruction / directive ------------------------------------------
      const insn = AsmExtractor.instructionOf(code);
      if (!insn) continue;
      const mn = insn.mnemonic;
      const mnLower = mn.toLowerCase();
      const operands = AsmExtractor.splitOperands(insn.operands);

      const refTarget = (operand: string | undefined, kind: 'calls' | 'references'): void => {
        if (operand === undefined) return;
        const target = AsmExtractor.namedTarget(operand);
        if (!target) return;
        const referenceName = target.startsWith('.') ? qualifyLocal(target) : target;
        this.addRef(scope(), referenceName, kind, lineNum, insn.column);
      };

      if (mn === 'S_CBRANCH') {
        // Generated-kernel macro form: `S_CBRANCH SOPP_CBRANCH_SCC1, .noidx`
        // — checked before the `s_cbranch*` branch shape below, which would
        // take the opcode operand as the target.
        refTarget(operands[1], 'references');
      } else if (mnLower === 'call' || mnLower === 'callq' || mnLower === 'lcall' || mnLower === 'bl' || mnLower === 'blx') {
        refTarget(operands[0], 'calls');
      } else if (
        mnLower === 'jmp' ||
        mnLower === 'jmpq' ||
        X86_JCC.has(mnLower) ||
        /^loop(?:e|ne|z|nz)?$/.test(mnLower) ||
        /^s_(?:branch|cbranch\w*)$/.test(mnLower) ||
        mn === 'S_BRA' ||
        mnLower === 'bra' ||
        /^bra\./i.test(mn)
      ) {
        refTarget(operands[0], 'references');
      } else if (/^b(?:\.[a-z]+)?$/i.test(mn) && operands.length === 1) {
        // AArch64 `b target` / `b.cond target`. One operand only, so a
        // stray `b` mnemonic elsewhere cannot mint a phantom branch.
        refTarget(operands[0], 'references');
      } else if (mnLower === 'cbz' || mnLower === 'cbnz' || mnLower === 'tbz' || mnLower === 'tbnz') {
        refTarget(operands[operands.length - 1], 'references');
      } else if (DATA_DIRECTIVES.has(mnLower)) {
        for (const operand of operands) refTarget(operand, 'references');
      }
      // Everything else is opaque: no node, no reference.
    }

    // Label end lines: a global runs to the next global, a local to the
    // next label of either kind (or EOF).
    for (let k = 0; k < labels.length; k++) {
      const { node, global } = labels[k]!;
      let end = rawLines.length;
      for (let j = k + 1; j < labels.length; j++) {
        if (global && !labels[j]!.global) continue;
        end = Math.max(node.startLine, labels[j]!.node.startLine - 1);
        break;
      }
      node.endLine = end;
    }

    // `global`/`extern` order is free: apply exports after the whole file.
    for (const { node } of labels) {
      if (exported.has(node.name)) {
        node.isExported = true;
        node.visibility = 'public';
      }
    }
  }
}
