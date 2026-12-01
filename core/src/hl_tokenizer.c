#include "hl_internal.h"
#include <ctype.h>

void hl_token_list_init(hl_token_list_t *list) {
    list->tokens = NULL;
    list->count = 0;
    list->capacity = 0;
}

void hl_token_list_free(hl_token_list_t *list) {
    if (!list) return;
    for (size_t i = 0; i < list->count; i++) {
        free(list->tokens[i]);
    }
    free(list->tokens);
    list->tokens = NULL;
    list->count = 0;
    list->capacity = 0;
}

static hl_status_t token_push(hl_token_list_t *list, const char *buf, size_t len) {
    if (len == 0) return HL_OK;
    if (list->count == list->capacity) {
        size_t new_cap = list->capacity ? list->capacity * 2 : 32;
        char **next = (char **)realloc(list->tokens, new_cap * sizeof(char *));
        if (!next) return HL_ERR_NOMEM;
        list->tokens = next;
        list->capacity = new_cap;
    }
    char *tok = hl_strndup(buf, len);
    if (!tok) return HL_ERR_NOMEM;
    list->tokens[list->count++] = tok;
    return HL_OK;
}

/* Decode one UTF-8 codepoint. Returns bytes consumed (>= 1). */
static size_t utf8_decode(const uint8_t *s, size_t remaining, uint32_t *out_cp) {
    uint8_t c = s[0];
    if (c < 0x80) {
        *out_cp = c;
        return 1;
    }
    if ((c & 0xE0) == 0xC0 && remaining >= 2 && (s[1] & 0xC0) == 0x80) {
        *out_cp = ((uint32_t)(c & 0x1F) << 6) | (uint32_t)(s[1] & 0x3F);
        return 2;
    }
    if ((c & 0xF0) == 0xE0 && remaining >= 3 &&
        (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80) {
        *out_cp = ((uint32_t)(c & 0x0F) << 12) |
                  ((uint32_t)(s[1] & 0x3F) << 6) |
                  (uint32_t)(s[2] & 0x3F);
        return 3;
    }
    if ((c & 0xF8) == 0xF0 && remaining >= 4 &&
        (s[1] & 0xC0) == 0x80 && (s[2] & 0xC0) == 0x80 && (s[3] & 0xC0) == 0x80) {
        *out_cp = ((uint32_t)(c & 0x07) << 18) |
                  ((uint32_t)(s[1] & 0x3F) << 12) |
                  ((uint32_t)(s[2] & 0x3F) << 6) |
                  (uint32_t)(s[3] & 0x3F);
        return 4;
    }
    *out_cp = c;
    return 1;
}

/* Encode one UTF-8 codepoint into buf (at least 4 bytes). Returns bytes written. */
static size_t utf8_encode(uint32_t cp, char *buf) {
    if (cp < 0x80) {
        buf[0] = (char)cp;
        return 1;
    } else if (cp < 0x800) {
        buf[0] = (char)(0xC0 | (cp >> 6));
        buf[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    } else if (cp < 0x10000) {
        buf[0] = (char)(0xE0 | (cp >> 12));
        buf[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        buf[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    } else {
        buf[0] = (char)(0xF0 | (cp >> 18));
        buf[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        buf[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        buf[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
}

static int is_cjk(uint32_t cp) {
    return (cp >= 0x4E00 && cp <= 0x9FFF) ||  /* CJK Unified Ideographs */
           (cp >= 0x3400 && cp <= 0x4DBF) ||  /* CJK Extension A */
           (cp >= 0xF900 && cp <= 0xFAFF) ||  /* CJK Compatibility Ideographs */
           (cp >= 0x3040 && cp <= 0x309F) ||  /* Hiragana */
           (cp >= 0x30A0 && cp <= 0x30FF) ||  /* Katakana */
           (cp >= 0xAC00 && cp <= 0xD7AF);    /* Hangul Syllables */
}

static int is_ascii_alnum(uint32_t cp) {
    return (cp >= 'a' && cp <= 'z') ||
           (cp >= 'A' && cp <= 'Z') ||
           (cp >= '0' && cp <= '9');
}

/*
 * Smart multilingual + code tokenizer:
 *  - Lowercases ASCII words and splits camelCase / PascalCase / snake_case.
 *    Example: "getUserID_v2" -> "get", "user", "id", "v2"
 *  - Emits both unigrams and overlapping bigrams for CJK runs.
 *    Example: "混合检索" -> "混", "合", "检", "索", "混合", "合检", "检索"
 *  - Handles accented Latin / non-CJK UTF-8 letters as word chunks.
 */
hl_status_t hl_tokenize(const char *text, hl_token_list_t *out) {
    if (!out) return HL_ERR_INVALID_ARG;
    hl_token_list_init(out);
    if (!text || text[0] == '\0') return HL_OK;

    const uint8_t *p = (const uint8_t *)text;
    size_t len = strlen(text);
    size_t i = 0;

    char word_buf[256];
    size_t word_len = 0;

    uint32_t prev_cjk = 0;
    uint32_t prev_ascii = 0;

    while (i < len) {
        uint32_t cp = 0;
        size_t adv = utf8_decode(p + i, len - i, &cp);

        if (is_ascii_alnum(cp)) {
            /* Split camelCase boundary: lower -> UPPER or acronym -> Word */
            int split_camel = 0;
            if (word_len > 0 && cp >= 'A' && cp <= 'Z') {
                if (prev_ascii >= 'a' && prev_ascii <= 'z') {
                    split_camel = 1;
                } else if (prev_ascii >= 'A' && prev_ascii <= 'Z' && i + adv < len) {
                    uint32_t next_cp = 0;
                    utf8_decode(p + i + adv, len - (i + adv), &next_cp);
                    if (next_cp >= 'a' && next_cp <= 'z') {
                        split_camel = 1;
                    }
                }
            }
            if (split_camel) {
                hl_status_t st = token_push(out, word_buf, word_len);
                if (st != HL_OK) { hl_token_list_free(out); return st; }
                word_len = 0;
            }

            char lower = (cp >= 'A' && cp <= 'Z') ? (char)(cp + 32) : (char)cp;
            if (word_len < sizeof(word_buf) - 1) {
                word_buf[word_len++] = lower;
            }
            prev_ascii = cp;
            prev_cjk = 0;
        } else if (is_cjk(cp)) {
            if (word_len > 0) {
                hl_status_t st = token_push(out, word_buf, word_len);
                if (st != HL_OK) { hl_token_list_free(out); return st; }
                word_len = 0;
            }
            char tmp[8];
            size_t n1 = utf8_encode(cp, tmp);
            hl_status_t st = token_push(out, tmp, n1);
            if (st != HL_OK) { hl_token_list_free(out); return st; }

            if (prev_cjk != 0) {
                size_t nb1 = utf8_encode(prev_cjk, tmp);
                size_t nb2 = utf8_encode(cp, tmp + nb1);
                st = token_push(out, tmp, nb1 + nb2);
                if (st != HL_OK) { hl_token_list_free(out); return st; }
            }
            prev_cjk = cp;
            prev_ascii = 0;
        } else if (cp >= 0xC0 && cp <= 0x024F) {
            /* Extended Latin letters (e.g., accented European words) */
            char enc[4];
            size_t en = utf8_encode(cp, enc);
            if (word_len + en < sizeof(word_buf) - 1) {
                memcpy(word_buf + word_len, enc, en);
                word_len += en;
            }
            prev_cjk = 0;
            prev_ascii = 0;
        } else {
            /* Delimiter (whitespace, punctuation, underscore, etc.) */
            if (word_len > 0) {
                hl_status_t st = token_push(out, word_buf, word_len);
                if (st != HL_OK) { hl_token_list_free(out); return st; }
                word_len = 0;
            }
            prev_cjk = 0;
            prev_ascii = 0;
        }

        i += adv;
    }

    if (word_len > 0) {
        hl_status_t st = token_push(out, word_buf, word_len);
        if (st != HL_OK) { hl_token_list_free(out); return st; }
    }

    return HL_OK;
}
