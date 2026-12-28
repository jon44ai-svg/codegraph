#include "tree_sitter/alloc.h"
#include "tree_sitter/parser.h"

#include <wctype.h>

enum TokenType {
    STRING_CONTENT,
    STRING_CLOSE,
    RAW_STRING_LITERAL_START,
    RAW_STRING_LITERAL_CONTENT,
    RAW_STRING_LITERAL_END,
    FLOAT_LITERAL,
    BLOCK_OUTER_DOC_MARKER,
    BLOCK_INNER_DOC_MARKER,
    BLOCK_COMMENT_CONTENT,
    LINE_DOC_CONTENT,
    ERROR_SENTINEL,
    ANTT_BLOCK,
    PROVE_BANG,
    PIN_MODIFIER,
    LOGIC_MODIFIER,
    LEVEL_MODIFIER,
    ASM_MODIFIER,
    SAFE_MODIFIER,
    FINALLY_WORD
};

typedef struct {
    uint8_t opening_hash_count;
} Scanner;

void *tree_sitter_rattle_external_scanner_create() { return ts_calloc(1, sizeof(Scanner)); }

void tree_sitter_rattle_external_scanner_destroy(void *payload) { ts_free((Scanner *)payload); }

unsigned tree_sitter_rattle_external_scanner_serialize(void *payload, char *buffer) {
    Scanner *scanner = (Scanner *)payload;
    buffer[0] = (char)scanner->opening_hash_count;
    return 1;
}

void tree_sitter_rattle_external_scanner_deserialize(void *payload, const char *buffer, unsigned length) {
    Scanner *scanner = (Scanner *)payload;
    scanner->opening_hash_count = 0;
    if (length == 1) {
        Scanner *scanner = (Scanner *)payload;
        scanner->opening_hash_count = buffer[0];
    }
}

static inline bool is_num_char(int32_t c) { return c == '_' || iswdigit(c); }

static inline void advance(TSLexer *lexer) { lexer->advance(lexer, false); }

static inline void skip(TSLexer *lexer) { lexer->advance(lexer, true); }

static inline bool process_string(TSLexer *lexer) {
    bool has_content = false;
    for (;;) {
        if (lexer->lookahead == '\"' || lexer->lookahead == '\\') {
            break;
        }
        if (lexer->eof(lexer)) {
            return false;
        }
        has_content = true;
        advance(lexer);
    }
    lexer->result_symbol = STRING_CONTENT;
    lexer->mark_end(lexer);
    return has_content;
}

static inline bool scan_raw_string_start(Scanner *scanner, TSLexer *lexer) {
    if (lexer->lookahead == 'b' || lexer->lookahead == 'c') {
        advance(lexer);
    }
    if (lexer->lookahead != 'r') {
        return false;
    }
    advance(lexer);

    uint8_t opening_hash_count = 0;
    while (lexer->lookahead == '#') {
        advance(lexer);
        opening_hash_count++;
    }

    if (lexer->lookahead != '"') {
        return false;
    }
    advance(lexer);
    scanner->opening_hash_count = opening_hash_count;

    lexer->result_symbol = RAW_STRING_LITERAL_START;
    return true;
}

static inline bool scan_raw_string_content(Scanner *scanner, TSLexer *lexer) {
    for (;;) {
        if (lexer->eof(lexer)) {
            return false;
        }
        if (lexer->lookahead == '"') {
            lexer->mark_end(lexer);
            advance(lexer);
            unsigned hash_count = 0;
            while (lexer->lookahead == '#' && hash_count < scanner->opening_hash_count) {
                advance(lexer);
                hash_count++;
            }
            if (hash_count == scanner->opening_hash_count) {
                lexer->result_symbol = RAW_STRING_LITERAL_CONTENT;
                return true;
            }
        } else {
            advance(lexer);
        }
    }
}

static inline bool scan_raw_string_end(Scanner *scanner, TSLexer *lexer) {
    advance(lexer);
    for (unsigned i = 0; i < scanner->opening_hash_count; i++) {
        advance(lexer);
    }
    lexer->result_symbol = RAW_STRING_LITERAL_END;
    return true;
}

static inline bool process_float_literal(TSLexer *lexer) {
    lexer->result_symbol = FLOAT_LITERAL;

    advance(lexer);
    while (is_num_char(lexer->lookahead)) {
        advance(lexer);
    }

    bool has_fraction = false, has_exponent = false;

    if (lexer->lookahead == '.') {
        has_fraction = true;
        advance(lexer);
        if (iswalpha(lexer->lookahead)) {
            // The dot is followed by a letter: 1.max(2) => not a float but an integer
            return false;
        }

        if (lexer->lookahead == '.') {
            return false;
        }
        while (is_num_char(lexer->lookahead)) {
            advance(lexer);
        }
    }

    lexer->mark_end(lexer);

    if (lexer->lookahead == 'e' || lexer->lookahead == 'E') {
        has_exponent = true;
        advance(lexer);
        if (lexer->lookahead == '+' || lexer->lookahead == '-') {
            advance(lexer);
        }
        if (!is_num_char(lexer->lookahead)) {
            return true;
        }
        advance(lexer);
        while (is_num_char(lexer->lookahead)) {
            advance(lexer);
        }

        lexer->mark_end(lexer);
    }

    if (!has_exponent && !has_fraction) {
        return false;
    }

    if (lexer->lookahead != 'u' && lexer->lookahead != 'i' && lexer->lookahead != 'f') {
        return true;
    }
    advance(lexer);
    if (!iswdigit(lexer->lookahead)) {
        return true;
    }

    while (iswdigit(lexer->lookahead)) {
        advance(lexer);
    }

    lexer->mark_end(lexer);
    return true;
}

static inline bool process_line_doc_content(TSLexer *lexer) {
    lexer->result_symbol = LINE_DOC_CONTENT;
    for (;;) {
        if (lexer->eof(lexer)) {
            return true;
        }
        if (lexer->lookahead == '\n') {
            // Include the newline in the doc content node.
            // Line endings are useful for markdown injection.
            advance(lexer);
            return true;
        }
        advance(lexer);
    }
}

typedef enum {
    LeftForwardSlash,
    LeftAsterisk,
    Continuing,
} BlockCommentState;

typedef struct {
    BlockCommentState state;
    unsigned nestingDepth;
} BlockCommentProcessing;

static inline void process_left_forward_slash(BlockCommentProcessing *processing, char current) {
    if (current == '*') {
        processing->nestingDepth += 1;
    }
    processing->state = Continuing;
};

static inline void process_left_asterisk(BlockCommentProcessing *processing, char current, TSLexer *lexer) {
    if (current == '*') {
        lexer->mark_end(lexer);
        processing->state = LeftAsterisk;
        return;
    }

    if (current == '/') {
        processing->nestingDepth -= 1;
    }

    processing->state = Continuing;
}

static inline void process_continuing(BlockCommentProcessing *processing, char current) {
    switch (current) {
        case '/':
            processing->state = LeftForwardSlash;
            break;
        case '*':
            processing->state = LeftAsterisk;
            break;
    }
}

static inline bool process_block_comment(TSLexer *lexer, const bool *valid_symbols) {
    char first = (char)lexer->lookahead;
    // The first character is stored so we can safely advance inside
    // these if blocks. However, because we only store one, we can only
    // safely advance 1 time. Since there's a chance that an advance could
    // happen in one state, we must advance in all states to ensure that
    // the program ends up in a sane state prior to processing the block
    // comment if need be.
    if (valid_symbols[BLOCK_INNER_DOC_MARKER] && first == '!') {
        lexer->result_symbol = BLOCK_INNER_DOC_MARKER;
        advance(lexer);
        return true;
    }
    if (valid_symbols[BLOCK_OUTER_DOC_MARKER] && first == '*') {
        advance(lexer);
        lexer->mark_end(lexer);
        // If the next token is a / that means that it's an empty block comment.
        if (lexer->lookahead == '/') {
            return false;
        }
        // If the next token is a * that means that this isn't a BLOCK_OUTER_DOC_MARKER
        // as BLOCK_OUTER_DOC_MARKER's only have 2 * not 3 or more.
        if (lexer->lookahead != '*') {
            lexer->result_symbol = BLOCK_OUTER_DOC_MARKER;
            return true;
        }
    } else {
        advance(lexer);
    }

    if (valid_symbols[BLOCK_COMMENT_CONTENT]) {
        BlockCommentProcessing processing = {Continuing, 1};
        // Manually set the current state based on the first character
        switch (first) {
            case '*':
                processing.state = LeftAsterisk;
                if (lexer->lookahead == '/') {
                    // This case can happen in an empty doc block comment
                    // like /*!*/. The comment has no contents, so bail.
                    return false;
                }
                break;
            case '/':
                processing.state = LeftForwardSlash;
                break;
            default:
                processing.state = Continuing;
                break;
        }

        // For the purposes of actually parsing rust code, this
        // is incorrect as it considers an unterminated block comment
        // to be an error. However, for the purposes of syntax highlighting
        // this should be considered successful as otherwise you are not able
        // to syntax highlight a block of code prior to closing the
        // block comment
        while (!lexer->eof(lexer) && processing.nestingDepth != 0) {
            // Set first to the current lookahead as that is the second character
            // as we force an advance in the above code when we are checking if we
            // need to handle a block comment inner or outer doc comment signifier
            // node
            first = (char)lexer->lookahead;
            switch (processing.state) {
                case LeftForwardSlash:
                    process_left_forward_slash(&processing, first);
                    break;
                case LeftAsterisk:
                    process_left_asterisk(&processing, first, lexer);
                    break;
                case Continuing:
                    lexer->mark_end(lexer);
                    process_continuing(&processing, first);
                    break;
                default:
                    break;
            }
            advance(lexer);
            if (first == '/' && processing.nestingDepth != 0) {
                lexer->mark_end(lexer);
            }
        }
        lexer->result_symbol = BLOCK_COMMENT_CONTENT;
        return true;
    }

    return false;
}

enum AnttMode {
    ANTT_GAP,
    ANTT_WORD,
    ANTT_IN_STRING,
    ANTT_ESCAPED_NAME,
    ANTT_BLOCK_COMMENT,
};

static bool is_antt_plain_byte(int32_t c) {
    return c >= ' ' && c <= '~' && c != '\'' && c != '\\';
}

static bool is_antt_escape_char(int32_t c) {
    return c == '\\' || c == '"' || c == '\'' || c == 'n' || c == 'r' || c == 't' || c == '0';
}

static bool is_antt_ends_word_ascii(int32_t c) {
    return c == ' ' || c == '\n' || c == '(' || c == ')' || c == '{' || c == '}' ||
           c == '.' || c == ';' || c == ',' || c == '@' || c == '"';
}

/// Mirrors antt_text::ends_word (antt_text.rt): after a closing quote or an
/// escaped name, whether the next character ends the word. May consume the
/// UTF-8 prefix bytes it inspects; *after_mode is the mode for whatever
/// follows those bytes.
static bool antt_ends_word_lookahead(TSLexer *lexer, enum AnttMode *after_mode) {
    *after_mode = ANTT_WORD;
    if (lexer->eof(lexer)) return false;
    int32_t c = lexer->lookahead;
    if (is_antt_ends_word_ascii(c)) return true;
    if (c == 0x00AB) {  // «
        advance(lexer);
        *after_mode = ANTT_ESCAPED_NAME;
        return true;
    }
    if (c == 0x00BB) {  // »
        advance(lexer);
        return true;
    }
    if (c == 0x2983 || c == 0x2984) {  // ⦃ ⦄
        advance(lexer);
        *after_mode = ANTT_GAP;
        return true;
    }
    return false;
}

/// Applies what an already-consumed byte would have done as ordinary code
/// (mode Word after "b'"), but only for the byte that was consumed while
/// speculating on a byte literal. Returns true when this byte is a code '}'
/// that ends the Antt block.
static bool antt_rollback_code_byte(TSLexer *lexer, int32_t b2, unsigned *depth,
                                    unsigned *comment_depth, enum AnttMode *mode,
                                    bool b3_consumed) {
    if (b2 == '}') {
        if (*depth == 1) return true;
        (*depth)--;
        *mode = b3_consumed ? ANTT_WORD : ANTT_GAP;
        return false;
    }
    if (b2 == '{') {
        if (!b3_consumed && !lexer->eof(lexer) && lexer->lookahead == '-') {
            advance(lexer);
            *comment_depth = 0;
            *mode = ANTT_BLOCK_COMMENT;
            return false;
        }
        (*depth)++;
        *mode = b3_consumed ? ANTT_WORD : ANTT_GAP;
        return false;
    }
    if (b2 == '"') {
        *mode = ANTT_IN_STRING;
        return false;
    }
    if (b3_consumed) {
        *mode = ANTT_WORD;
        return false;
    }
    if (b2 == ' ' || b2 == '\n' || b2 == '(' || b2 == ')' || b2 == '.' ||
        b2 == ';' || b2 == ',' || b2 == '@') {
        *mode = ANTT_GAP;
    } else {
        *mode = ANTT_WORD;
    }
    return false;
}

/// Tries the AnTT byte-char literal b'X' / b'\x' while at 'b' in Gap mode.
/// A valid literal is consumed and the caller resumes in Word mode. An
/// invalid literal falls back to ordinary code; returns true if a code '}'
/// at depth 1 ended the block (mark_end is already at the end of that '}').
static bool scan_antt_byte_literal(TSLexer *lexer, unsigned *depth,
                                   unsigned *comment_depth, enum AnttMode *mode) {
    advance(lexer);  // consume 'b'
    if (lexer->eof(lexer) || lexer->lookahead != '\'') {
        *mode = ANTT_WORD;
        return false;
    }
    advance(lexer);  // consume '\''
    if (lexer->eof(lexer)) {
        *mode = ANTT_WORD;
        return false;
    }
    int32_t b2 = lexer->lookahead;
    if (b2 != '\\' && !is_antt_plain_byte(b2)) {
        *mode = ANTT_WORD;
        return false;
    }
    if (b2 == '\\') {
        advance(lexer);  // consume backslash
        if (lexer->eof(lexer) || !is_antt_escape_char(lexer->lookahead)) {
            *mode = ANTT_WORD;
            return false;
        }
        int32_t b3 = lexer->lookahead;
        advance(lexer);  // consume escape char
        if (lexer->eof(lexer) || lexer->lookahead != '\'') {
            if (b3 == '"' && !lexer->eof(lexer)) {
                *mode = ANTT_IN_STRING;
            } else if (b3 == '"') {
                *mode = ANTT_IN_STRING;
            } else {
                *mode = ANTT_WORD;
            }
            return false;
        }
        advance(lexer);  // consume closing quote
        enum AnttMode after_mode = ANTT_WORD;
        if (antt_ends_word_lookahead(lexer, &after_mode)) {
            *mode = after_mode;
            return false;
        }
        if (b3 == '"') {
            *mode = ANTT_IN_STRING;
        } else {
            *mode = ANTT_WORD;
        }
        return false;
    }
    // Plain byte.
    bool b2_is_close = (b2 == '}');
    unsigned depth_before = *depth;
    advance(lexer);  // consume the byte; lookahead is now byte 3
    if (b2_is_close && depth_before == 1) {
        // If the literal turns out invalid this '}' ends the block. Remember
        // that end position; a later mark_end on a valid literal moves it on.
        lexer->mark_end(lexer);
    }
    if (lexer->eof(lexer)) {
        if (b2_is_close && depth_before == 1) return true;
        *mode = ANTT_WORD;
        return false;
    }
    int32_t b3 = lexer->lookahead;
    if (b3 != '\'') {
        // Invalid: b2 becomes ordinary code.
        if (b2_is_close && depth_before == 1) return true;
        return antt_rollback_code_byte(lexer, b2, depth, comment_depth, mode, false);
    }
    advance(lexer);  // consume closing quote
    enum AnttMode after_mode = ANTT_WORD;
    if (antt_ends_word_lookahead(lexer, &after_mode)) {
        *mode = after_mode;
        return false;
    }
    // Invalid because the character after the closing quote continues a word.
    if (b2_is_close && depth_before == 1) return true;
    return antt_rollback_code_byte(lexer, b2, depth, comment_depth, mode, true);
}

/// Scans the AnTT text of a contract clause or prove! body. Follows the
/// AnTT lexical rules (antt_text.rt): -- line comments only at token gaps,
/// nested {- -} block comments, double-quoted strings that end at newlines,
/// b'X'/b'\x' byte-char literals, «...» escaped names, and brace balancing.
static bool scan_antt_block(TSLexer *lexer) {
    if (lexer->lookahead != '{') {
        return false;
    }
    advance(lexer);
    unsigned depth = 1;
    unsigned comment_depth = 0;
    enum AnttMode mode = ANTT_GAP;
    while (!lexer->eof(lexer)) {
        int32_t c = lexer->lookahead;
        if (mode == ANTT_BLOCK_COMMENT) {
            if (c == '{') {
                advance(lexer);
                if (!lexer->eof(lexer) && lexer->lookahead == '-') {
                    advance(lexer);
                    comment_depth++;
                }
                continue;
            }
            if (c == '-') {
                advance(lexer);
                if (!lexer->eof(lexer) && lexer->lookahead == '}') {
                    advance(lexer);
                    if (comment_depth == 0) {
                        mode = ANTT_GAP;
                    } else {
                        comment_depth--;
                    }
                }
                continue;
            }
            advance(lexer);
            continue;
        }
        if (mode == ANTT_IN_STRING) {
            if (c == '"') {
                advance(lexer);
                mode = ANTT_GAP;
                continue;
            }
            if (c == '\n') {
                advance(lexer);
                mode = ANTT_GAP;
                continue;
            }
            if (c == '\\') {
                advance(lexer);
                if (lexer->eof(lexer)) return false;
                if (lexer->lookahead != '\n') {
                    advance(lexer);
                }
                continue;
            }
            advance(lexer);
            continue;
        }
        if (mode == ANTT_ESCAPED_NAME) {
            if (c == '\n') {
                advance(lexer);
                mode = ANTT_GAP;
                continue;
            }
            if (c == 0x00BB) {  // »
                advance(lexer);
                mode = ANTT_GAP;
                continue;
            }
            advance(lexer);
            continue;
        }

        // Code: Gap or Word.
        if (c == '}') {
            advance(lexer);
            if (depth == 1) {
                lexer->mark_end(lexer);
                lexer->result_symbol = ANTT_BLOCK;
                return true;
            }
            depth--;
            mode = ANTT_GAP;
            continue;
        }
        if (c == '{') {
            advance(lexer);
            if (lexer->eof(lexer)) return false;
            if (lexer->lookahead == '-') {
                advance(lexer);
                comment_depth = 0;
                mode = ANTT_BLOCK_COMMENT;
                continue;
            }
            depth++;
            mode = ANTT_GAP;
            continue;
        }
        if (c == '"') {
            advance(lexer);
            mode = ANTT_IN_STRING;
            continue;
        }
        if (c == 0x00AB) {  // «
            advance(lexer);
            mode = ANTT_ESCAPED_NAME;
            continue;
        }
        if (c == 0x2983 || c == 0x2984) {  // ⦃ ⦄
            advance(lexer);
            mode = ANTT_GAP;
            continue;
        }
        if (c == '.') {
            advance(lexer);
            if (lexer->eof(lexer)) {
                mode = ANTT_GAP;
                continue;
            }
            if (lexer->lookahead == 'b') {
                advance(lexer);
                if (!lexer->eof(lexer) && lexer->lookahead == '\'') {
                    mode = ANTT_WORD;  // .b' never starts a byte literal
                    continue;
                }
                mode = ANTT_WORD;
                continue;
            }
            mode = ANTT_GAP;
            continue;
        }
        if (c == 'b' && mode == ANTT_GAP) {
            if (scan_antt_byte_literal(lexer, &depth, &comment_depth, &mode)) {
                lexer->result_symbol = ANTT_BLOCK;
                return true;
            }
            continue;
        }
        if (c == '-' && mode == ANTT_GAP) {
            advance(lexer);
            if (lexer->eof(lexer)) return false;
            if (lexer->lookahead == '-') {
                while (!lexer->eof(lexer) && lexer->lookahead != '\n') {
                    advance(lexer);
                }
                if (!lexer->eof(lexer) && lexer->lookahead == '\n') {
                    advance(lexer);
                }
                mode = ANTT_GAP;
                continue;
            }
            mode = ANTT_WORD;
            continue;
        }
        if (c == ' ' || c == '\n' || c == '(' || c == ')' || c == ';' ||
            c == ',' || c == '@') {
            advance(lexer);
            mode = ANTT_GAP;
            continue;
        }
        advance(lexer);
        mode = ANTT_WORD;
    }
    return false;
}

static bool consume_word_rest(TSLexer *lexer, const char *rest) {
    for (const char *p = rest; *p; p++) {
        if (lexer->lookahead != (int32_t)(unsigned char)*p) {
            return false;
        }
        advance(lexer);
    }
    return true;
}

/// After a contextual keyword was consumed: require a word boundary, then a
/// whitespace-separated next token that is an identifier (or, when type_starts
/// is set, a type/path/`&`/`(`/`[`/`*` prefix as Rattle's at_pin allows).
static bool finish_context_word(TSLexer *lexer, bool type_starts, enum TokenType symbol) {
    int32_t after = lexer->lookahead;
    if (after == '_' || iswalnum(after) || after == '#') {
        return false;
    }
    lexer->mark_end(lexer);
    while (iswspace(lexer->lookahead)) {
        advance(lexer);
    }
    int32_t next = lexer->lookahead;
    if (next == '_' || iswalpha(next)) {
        lexer->result_symbol = symbol;
        return true;
    }
    if (type_starts && (next == '&' || next == '(' || next == '[' || next == '*')) {
        lexer->result_symbol = symbol;
        return true;
    }
    return false;
}

static bool finish_prove_bang(TSLexer *lexer) {
    int32_t after = lexer->lookahead;
    if (after == '_' || iswalnum(after) || after == '#') {
        return false;
    }
    lexer->mark_end(lexer);
    while (iswspace(lexer->lookahead)) {
        advance(lexer);
    }
    if (lexer->lookahead != '!') {
        return false;
    }
    advance(lexer);
    // `!=` is one token (Ne) in Rattle, so `prove != 0` is not a prove!.
    if (lexer->lookahead == '=') {
        return false;
    }
    lexer->mark_end(lexer);
    lexer->result_symbol = PROVE_BANG;
    return true;
}

/// Scans the contextual words `pin`, `prove`, `logic`, `level` in one pass so
/// that a failed attempt for one word never leaves the lexer advanced for the
/// next candidate (they share first characters: p..., l...).
static bool scan_context_tokens(TSLexer *lexer, const bool *valid_symbols) {
    int32_t c = lexer->lookahead;
    if (c == 'p' && (valid_symbols[PIN_MODIFIER] || valid_symbols[PROVE_BANG])) {
        advance(lexer);
        if (lexer->lookahead == 'i' && valid_symbols[PIN_MODIFIER]) {
            advance(lexer);
            if (consume_word_rest(lexer, "n")) {
                if (finish_context_word(lexer, true, PIN_MODIFIER)) {
                    return true;
                }
            }
            return false;
        }
        if (lexer->lookahead == 'r' && valid_symbols[PROVE_BANG]) {
            advance(lexer);
            if (consume_word_rest(lexer, "ove")) {
                if (finish_prove_bang(lexer)) {
                    return true;
                }
            }
            return false;
        }
        return false;
    }
    if (c == 'f' && valid_symbols[FINALLY_WORD]) {
        advance(lexer);
        if (consume_word_rest(lexer, "inally")) {
            int32_t after = lexer->lookahead;
            if (!(after == '_' || iswalnum(after) || after == '#')) {
                lexer->mark_end(lexer);
                lexer->result_symbol = FINALLY_WORD;
                return true;
            }
        }
        return false;
    }
    if (c == 'a' && valid_symbols[ASM_MODIFIER]) {
        advance(lexer);
        if (consume_word_rest(lexer, "sm") &&
            finish_context_word(lexer, false, ASM_MODIFIER)) {
            return true;
        }
        return false;
    }
    if (c == 's' && valid_symbols[SAFE_MODIFIER]) {
        advance(lexer);
        if (consume_word_rest(lexer, "afe") &&
            finish_context_word(lexer, false, SAFE_MODIFIER)) {
            return true;
        }
        return false;
    }
    if (c == 'l' && (valid_symbols[LOGIC_MODIFIER] || valid_symbols[LEVEL_MODIFIER])) {
        advance(lexer);
        if (lexer->lookahead == 'o' && valid_symbols[LOGIC_MODIFIER]) {
            advance(lexer);
            if (consume_word_rest(lexer, "gic") &&
                finish_context_word(lexer, false, LOGIC_MODIFIER)) {
                return true;
            }
            return false;
        }
        if (lexer->lookahead == 'e' && valid_symbols[LEVEL_MODIFIER]) {
            advance(lexer);
            if (consume_word_rest(lexer, "vel") &&
                finish_context_word(lexer, false, LEVEL_MODIFIER)) {
                return true;
            }
            return false;
        }
        return false;
    }
    return false;
}

bool tree_sitter_rattle_external_scanner_scan(void *payload, TSLexer *lexer, const bool *valid_symbols) {
    // The documentation states that if the lexical analysis fails for some reason
    // they will mark every state as valid and pass it to the external scanner
    // However, we can't do anything to help them recover in that case so we
    // should just fail.
    /*
      link: https://tree-sitter.github.io/tree-sitter/creating-parsers#external-scanners
      If a syntax error is encountered during regular parsing, Tree-sitter’s
      first action during error recovery will be to call the external scanner’s
      scan function with all tokens marked valid. The scanner should detect this
      case and handle it appropriately. One simple method of detection is to add
      an unused token to the end of the externals array, for example

      externals: $ => [$.token1, $.token2, $.error_sentinel],

      then check whether that token is marked valid to determine whether
      Tree-sitter is in error correction mode.
    */
    if (valid_symbols[ERROR_SENTINEL]) {
        return false;
    }

    Scanner *scanner = (Scanner *)payload;

    if (valid_symbols[BLOCK_COMMENT_CONTENT] || valid_symbols[BLOCK_INNER_DOC_MARKER] ||
        valid_symbols[BLOCK_OUTER_DOC_MARKER]) {
        return process_block_comment(lexer, valid_symbols);
    }

    if (valid_symbols[STRING_CONTENT] && !valid_symbols[FLOAT_LITERAL]) {
        if (process_string(lexer)) return true;
        // process_string returns false when the next char is '"' or '\' (no
        // content to emit). Fall through so STRING_CLOSE can consume the '"'.
    }

    if (valid_symbols[STRING_CLOSE] && lexer->lookahead == '"') {
        advance(lexer);
        lexer->result_symbol = STRING_CLOSE;
        lexer->mark_end(lexer);
        return true;
    }

    if (valid_symbols[LINE_DOC_CONTENT]) {
        return process_line_doc_content(lexer);
    }

    while (iswspace(lexer->lookahead)) {
        skip(lexer);
    }

    if (valid_symbols[RAW_STRING_LITERAL_START] &&
        (lexer->lookahead == 'r' || lexer->lookahead == 'b' || lexer->lookahead == 'c')) {
        return scan_raw_string_start(scanner, lexer);
    }

    if (valid_symbols[RAW_STRING_LITERAL_CONTENT]) {
        return scan_raw_string_content(scanner, lexer);
    }

    if (valid_symbols[RAW_STRING_LITERAL_END] && lexer->lookahead == '"') {
        return scan_raw_string_end(scanner, lexer);
    }

    if (valid_symbols[FLOAT_LITERAL] && iswdigit(lexer->lookahead)) {
        return process_float_literal(lexer);
    }

    if (valid_symbols[ANTT_BLOCK]) {
        return scan_antt_block(lexer);
    }

    if (scan_context_tokens(lexer, valid_symbols)) {
        return true;
    }

    return false;
}
