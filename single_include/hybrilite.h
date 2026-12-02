/*
 * HybriLite v0.3.0 — Single-Header C99 Hybrid Search Engine
 * https://github.com/fracturer2025/hybrilite | MIT License
 *
 * Usage:
 *   In exactly ONE C/C++ source file, define HYBRILITE_IMPLEMENTATION
 *   before including this header:
 *
 *     #define HYBRILITE_IMPLEMENTATION
 *     #include "hybrilite.h"
 *
 *   Link with -lm on Unix/Linux.
 */

#if defined(HYBRILITE_IMPLEMENTATION) && !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#ifndef HYBRILITE_H
#define HYBRILITE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status codes */
typedef enum {
    HL_OK = 0,
    HL_ERR_INVALID_ARG = -1,
    HL_ERR_NOMEM = -2,
    HL_ERR_IO = -3,
    HL_ERR_CORRUPT = -4,
    HL_ERR_DIM_MISMATCH = -5,
    HL_ERR_NOT_FOUND = -6
} hl_status_t;

/* Vector quantization modes */
typedef enum {
    HL_QUANT_F32 = 0,
    HL_QUANT_INT8 = 1
} hl_quant_t;

/* Hybrid fusion modes */
typedef enum {
    HL_FUSION_RRF = 0,
    HL_FUSION_WEIGHTED = 1
} hl_fusion_t;

/* Metadata value types */
typedef enum {
    HL_META_STR = 1,
    HL_META_INT = 2,
    HL_META_FLOAT = 3,
    HL_META_BOOL = 4
} hl_meta_type_t;

/* Metadata entry */
typedef struct {
    const char *key;
    hl_meta_type_t type;
    union {
        const char *str_val;
        int64_t int_val;
        double float_val;
        int bool_val;
    } val;
} hl_meta_entry_t;

/* Filter comparison operators */
typedef enum {
    HL_OP_EQ = 0,
    HL_OP_NE = 1,
    HL_OP_GT = 2,
    HL_OP_GTE = 3,
    HL_OP_LT = 4,
    HL_OP_LTE = 5,
    HL_OP_IN = 6,
    HL_OP_PREFIX = 7,
    HL_OP_CONTAINS = 8,
    HL_OP_EXISTS = 9
} hl_filter_op_t;

/* Single filter condition */
typedef struct {
    const char *key;
    hl_filter_op_t op;
    hl_meta_type_t type;
    /* For scalar ops (EQ..LTE): */
    union {
        const char *str_val;
        int64_t int_val;
        double float_val;
        int bool_val;
    } val;
    /* For HL_OP_IN: */
    const hl_meta_entry_t *in_values;
    size_t in_count;
} hl_filter_cond_t;

/* Search parameters */
typedef struct {
    const char *query_text;       /* Optional UTF-8 text query for BM25 (NULL to disable) */
    const float *query_vector;    /* Optional float32 vector of length dim (NULL to disable) */
    const hl_filter_cond_t *filters;
    size_t filter_count;
    hl_fusion_t fusion;           /* HL_FUSION_RRF or HL_FUSION_WEIGHTED */
    double alpha;                 /* Vector weight in [0.0, 1.0]; BM25 weight is (1.0 - alpha) */
    double rrf_k;                 /* RRF constant k (default 60.0 if <= 0) */
    double half_life_days;        /* Exponential recency decay half-life in days (<= 0 disables) */
    double now_ts;                /* Reference Unix timestamp for decay (<= 0 uses current time) */
    size_t top_k;                 /* Maximum hits to return (default 10 if 0) */
    uint32_t nprobe;              /* IVF clusters to probe (0 uses index default) */
} hl_search_params_t;

/* Single search result (returned array must be freed with hl_free_hits) */
typedef struct {
    char *id;
    char *text;
    double score;
    double bm25_score;
    double vector_score;
    double timestamp;
    hl_meta_entry_t *meta;
    size_t meta_count;
} hl_search_hit_t;

/* Document snapshot returned by hl_get (must be freed with hl_free_doc) */
typedef struct {
    char *id;
    char *text;
    double timestamp;
    int has_vector;
    float *vector;
    uint32_t dim;
    hl_meta_entry_t *meta;
    size_t meta_count;
} hl_doc_view_t;

/* Database statistics */
typedef struct {
    size_t doc_count;
    size_t total_slots;
    size_t dead_slots;
    size_t unique_terms;
    uint32_t dim;
    hl_quant_t quantize;
    size_t file_size_bytes;
    int ivf_built;
    uint32_t ivf_nlist;
    uint32_t ivf_nprobe;
} hl_stats_t;

/* Opaque database handle */
typedef struct hl_db hl_db_t;

/* Lifecycle */
hl_status_t hl_open(const char *path, uint32_t dim, hl_quant_t quantize, hl_db_t **out_db);
void hl_close(hl_db_t *db);

/* CRUD */
hl_status_t hl_upsert(
    hl_db_t *db,
    const char *id,
    const char *text,
    const float *vector,
    const hl_meta_entry_t *meta,
    size_t meta_count,
    double timestamp
);

hl_status_t hl_get(hl_db_t *db, const char *id, hl_doc_view_t *out_doc);
void hl_free_doc(hl_doc_view_t *doc);

hl_status_t hl_delete(hl_db_t *db, const char *id, int *out_deleted);

/* Batch WAL control (defers fflush until hl_end_batch for fast bulk ingestion) */
hl_status_t hl_begin_batch(hl_db_t *db);
hl_status_t hl_end_batch(hl_db_t *db);

/* Filtered ID Listing */
hl_status_t hl_list_ids(
    hl_db_t *db,
    const hl_filter_cond_t *filters,
    size_t filter_count,
    size_t offset,
    size_t limit,
    char ***out_ids,
    size_t *out_count
);
void hl_free_ids(char **ids, size_t count);

/* Hybrid Search */
hl_status_t hl_search(
    hl_db_t *db,
    const hl_search_params_t *params,
    hl_search_hit_t **out_hits,
    size_t *out_count
);
void hl_free_hits(hl_search_hit_t *hits, size_t count);

/* Approximate Vector Index (IVF) */
hl_status_t hl_build_index(hl_db_t *db, uint32_t nlist, uint32_t nprobe, uint32_t max_iters);
void hl_drop_index(hl_db_t *db);

/* Maintenance & Introspection */
hl_status_t hl_compact(hl_db_t *db);
hl_status_t hl_stats(hl_db_t *db, hl_stats_t *out_stats);
size_t hl_count(const hl_db_t *db);
const char *hl_strerror(hl_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* HYBRILITE_H */

#ifdef HYBRILITE_IMPLEMENTATION
#ifndef HYBRILITE_IMPLEMENTATION_DONE
#define HYBRILITE_IMPLEMENTATION_DONE

#ifdef __cplusplus
extern "C" {
#endif

/* ===== Internal Header (hl_internal.h) ===== */
#ifndef HL_INTERNAL_H
#define HL_INTERNAL_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Portable strdup */
static inline char *hl_strdup(const char *s) {
    if (!s) return NULL;
    size_t n = strlen(s);
    char *copy = (char *)malloc(n + 1);
    if (!copy) return NULL;
    memcpy(copy, s, n + 1);
    return copy;
}

static inline char *hl_strndup(const char *s, size_t n) {
    char *copy = (char *)malloc(n + 1);
    if (!copy) return NULL;
    if (n > 0) memcpy(copy, s, n);
    copy[n] = '\0';
    return copy;
}

/* FNV-1a 64-bit hash */
static inline uint64_t hl_hash_bytes(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

/* Owned metadata item stored inside a document */
typedef struct {
    char *key;
    hl_meta_type_t type;
    union {
        char *str_val;
        int64_t int_val;
        double float_val;
        int bool_val;
    } val;
} hl_meta_owned_t;

/* Internal document slot */
typedef struct {
    uint8_t alive;
    uint8_t has_vec;
    char *id;
    char *text;
    double timestamp;
    uint32_t doc_len; /* token count */
    hl_meta_owned_t *meta;
    size_t meta_count;
} hl_doc_slot_t;

/* ID -> slot open-addressing hash map */
typedef struct {
    char *key;
    uint64_t hash;
    uint32_t slot;
    uint8_t state; /* 0=empty, 1=occupied, 2=tombstone */
} hl_id_entry_t;

typedef struct {
    hl_id_entry_t *entries;
    size_t capacity;
    size_t count;
    size_t tombstones;
} hl_id_map_t;

/* Token list produced by tokenizer */
typedef struct {
    char **tokens;
    size_t count;
    size_t capacity;
} hl_token_list_t;

/* BM25 posting & inverted index */
typedef struct {
    uint32_t slot;
    uint32_t tf;
} hl_posting_t;

typedef struct {
    char *term;
    uint64_t hash;
    uint32_t live_df;
    hl_posting_t *postings;
    size_t count;
    size_t capacity;
    uint8_t occupied;
} hl_term_entry_t;

typedef struct {
    hl_term_entry_t *buckets;
    size_t capacity;
    size_t unique_terms;
    uint64_t total_doc_len;
} hl_bm25_index_t;

typedef struct {
    uint32_t *slots;
    size_t count;
    size_t capacity;
} hl_ivf_bucket_t;

typedef struct {
    int built;
    uint32_t nlist;
    uint32_t default_nprobe;
    float *centroids; /* nlist * dim, L2-normalized */
    hl_ivf_bucket_t *buckets;
} hl_ivf_index_t;

/* Full database structure */
struct hl_db {
    char *path; /* NULL for :memory: */
    FILE *fp;
    uint32_t dim;
    hl_quant_t quantize;

    hl_doc_slot_t *docs;
    size_t doc_slots;
    size_t doc_cap;
    size_t live_count;

    /* Contiguous vector arena indexed by slot */
    float *vecs_f32;       /* used when quantize == HL_QUANT_F32 */
    int8_t *vecs_i8;       /* used when quantize == HL_QUANT_INT8 */
    float *vecs_i8_scale;  /* per-slot quantization scale */

    hl_id_map_t id_map;
    hl_bm25_index_t bm25;
    hl_ivf_index_t ivf;
    int in_batch;
};

/* ---------- Tokenizer (hl_tokenizer.c) ---------- */
void hl_token_list_init(hl_token_list_t *list);
void hl_token_list_free(hl_token_list_t *list);
hl_status_t hl_tokenize(const char *text, hl_token_list_t *out);

/* ---------- Vector & SIMD (hl_vector.c) ---------- */
int hl_vec_normalize(const float *src, float *dst, uint32_t dim);
void hl_vec_quantize_i8(const float *unit_src, int8_t *dst_i8, float *out_scale, uint32_t dim);
void hl_vec_dequantize_i8(const int8_t *src_i8, float scale, float *dst, uint32_t dim);
float hl_dot_f32(const float *a, const float *b, uint32_t dim);
float hl_dot_f32_i8(const float *a, const int8_t *b, float b_scale, uint32_t dim);

/* ---------- BM25 Inverted Index (hl_bm25.c) ---------- */
void hl_bm25_init(hl_bm25_index_t *idx);
void hl_bm25_free(hl_bm25_index_t *idx);
hl_status_t hl_bm25_add_doc(hl_bm25_index_t *idx, uint32_t slot, const char *text, uint32_t *out_doc_len);
void hl_bm25_remove_doc(hl_bm25_index_t *idx, const char *text, uint32_t doc_len);
hl_status_t hl_bm25_score(
    const hl_db_t *db,
    const char *query,
    const uint8_t *pass_mask,
    double *scores_out /* length db->doc_slots, caller zeroed */
);

/* ---------- Metadata & Pre-Filter (hl_filter.c) ---------- */
void hl_meta_owned_free(hl_meta_owned_t *meta, size_t count);
hl_status_t hl_meta_clone_to_owned(
    const hl_meta_entry_t *src,
    size_t count,
    hl_meta_owned_t **out_dst
);
hl_status_t hl_meta_clone_to_public(
    const hl_meta_owned_t *src,
    size_t count,
    hl_meta_entry_t **out_dst
);
void hl_meta_public_free(hl_meta_entry_t *meta, size_t count);
int hl_doc_matches_filters(
    const hl_doc_slot_t *doc,
    const hl_filter_cond_t *filters,
    size_t filter_count
);

/* ---------- IVF Approximate Index (hl_ivf.c) ---------- */
void hl_ivf_init(hl_ivf_index_t *ivf);
void hl_ivf_free(hl_ivf_index_t *ivf);
hl_status_t hl_ivf_build(hl_db_t *db, uint32_t nlist, uint32_t nprobe, uint32_t max_iters);
hl_status_t hl_ivf_restore(hl_db_t *db, uint32_t nlist, uint32_t nprobe, const float *centroids);
hl_status_t hl_ivf_add_slot(hl_db_t *db, uint32_t slot);
hl_status_t hl_ivf_score(
    const hl_db_t *db,
    const float *q_unit,
    const uint8_t *pass_mask,
    uint32_t nprobe,
    double *vec_scores,
    uint8_t *has_vec_score
);

/* ---------- Single-File Storage (hl_storage.c) ---------- */
uint32_t hl_crc32(const void *data, size_t len);
hl_status_t hl_storage_open_and_replay(hl_db_t *db);
hl_status_t hl_storage_append_upsert(hl_db_t *db, uint32_t slot);
hl_status_t hl_storage_append_delete(hl_db_t *db, const char *id);
hl_status_t hl_storage_append_ivf(hl_db_t *db);
hl_status_t hl_storage_append_ivf_drop(hl_db_t *db);
hl_status_t hl_storage_flush(hl_db_t *db);
hl_status_t hl_storage_compact(hl_db_t *db);
size_t hl_storage_file_size(const hl_db_t *db);

/* ---------- Internal upsert helper used by storage replay (hl_engine.c) ---------- */
hl_status_t hl_engine_apply_upsert(
    hl_db_t *db,
    const char *id,
    const char *text,
    int has_vec,
    const float *unit_vec_f32,
    const int8_t *vec_i8,
    float vec_i8_scale,
    const hl_meta_entry_t *meta,
    size_t meta_count,
    double timestamp,
    uint32_t *out_slot
);
hl_status_t hl_engine_apply_delete(hl_db_t *db, const char *id, int *out_deleted);

#endif /* HL_INTERNAL_H */

/* ===== core/src/hl_tokenizer.c ===== */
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

/* ===== core/src/hl_vector.c ===== */
#include <math.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

int hl_vec_normalize(const float *src, float *dst, uint32_t dim) {
    double sum_sq = 0.0;
    for (uint32_t i = 0; i < dim; i++) {
        double v = (double)src[i];
        sum_sq += v * v;
    }
    if (sum_sq <= 1e-24) {
        memset(dst, 0, (size_t)dim * sizeof(float));
        return 0;
    }
    float inv_norm = (float)(1.0 / sqrt(sum_sq));
    for (uint32_t i = 0; i < dim; i++) {
        dst[i] = src[i] * inv_norm;
    }
    return 1;
}

void hl_vec_quantize_i8(const float *unit_src, int8_t *dst_i8, float *out_scale, uint32_t dim) {
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < dim; i++) {
        float a = fabsf(unit_src[i]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 1e-12f) {
        memset(dst_i8, 0, dim);
        *out_scale = 0.0f;
        return;
    }
    float scale = max_abs / 127.0f;
    float inv_scale = 127.0f / max_abs;
    for (uint32_t i = 0; i < dim; i++) {
        float q = unit_src[i] * inv_scale;
        int qi = (int)(q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        dst_i8[i] = (int8_t)qi;
    }
    *out_scale = scale;
}

void hl_vec_dequantize_i8(const int8_t *src_i8, float scale, float *dst, uint32_t dim) {
    for (uint32_t i = 0; i < dim; i++) {
        dst[i] = (float)src_i8[i] * scale;
    }
}

float hl_dot_f32(const float *a, const float *b, uint32_t dim) {
    uint32_t i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, vb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, vb));
#endif
    }
    __m128 low = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    for (; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#elif defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (; i + 4 <= dim; i += 4) {
        float32x4_t va = vld1q_f32(a + i);
        float32x4_t vb = vld1q_f32(b + i);
        acc = vmlaq_f32(acc, va, vb);
    }
    float tmp[4];
    vst1q_f32(tmp, acc);
    float sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    for (; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < dim; i++) {
        sum += a[i] * b[i];
    }
    return sum;
#endif
}

float hl_dot_f32_i8(const float *a, const int8_t *b, float b_scale, uint32_t dim) {
    if (b_scale == 0.0f) return 0.0f;
    uint32_t i = 0;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m128i qb = _mm_loadl_epi64((const __m128i *)(b + i));
        __m256i ib = _mm256_cvtepi8_epi32(qb);
        __m256 fb = _mm256_cvtepi32_ps(ib);
#if defined(__FMA__)
        acc = _mm256_fmadd_ps(va, fb, acc);
#else
        acc = _mm256_add_ps(acc, _mm256_mul_ps(va, fb));
#endif
    }
    __m128 low = _mm256_castps256_ps128(acc);
    __m128 high = _mm256_extractf128_ps(acc, 1);
    __m128 sum128 = _mm_add_ps(low, high);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);
    for (; i < dim; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum * b_scale;
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (; i + 4 <= dim; i += 4) {
        s0 += a[i] * (float)b[i];
        s1 += a[i + 1] * (float)b[i + 1];
        s2 += a[i + 2] * (float)b[i + 2];
        s3 += a[i + 3] * (float)b[i + 3];
    }
    float sum = (s0 + s1) + (s2 + s3);
    for (; i < dim; i++) {
        sum += a[i] * (float)b[i];
    }
    return sum * b_scale;
#endif
}

/* ===== core/src/hl_bm25.c ===== */
#include <math.h>

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

void hl_bm25_init(hl_bm25_index_t *idx) {
    idx->buckets = NULL;
    idx->capacity = 0;
    idx->unique_terms = 0;
    idx->total_doc_len = 0;
}

void hl_bm25_free(hl_bm25_index_t *idx) {
    if (!idx) return;
    for (size_t i = 0; i < idx->capacity; i++) {
        if (idx->buckets[i].occupied) {
            free(idx->buckets[i].term);
            free(idx->buckets[i].postings);
        }
    }
    free(idx->buckets);
    hl_bm25_init(idx);
}

static hl_status_t bm25_rehash(hl_bm25_index_t *idx, size_t new_cap) {
    hl_term_entry_t *nb = (hl_term_entry_t *)calloc(new_cap, sizeof(hl_term_entry_t));
    if (!nb) return HL_ERR_NOMEM;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < idx->capacity; i++) {
        if (!idx->buckets[i].occupied) continue;
        size_t pos = (size_t)(idx->buckets[i].hash & mask);
        while (nb[pos].occupied) {
            pos = (pos + 1) & mask;
        }
        nb[pos] = idx->buckets[i];
    }
    free(idx->buckets);
    idx->buckets = nb;
    idx->capacity = new_cap;
    return HL_OK;
}

static hl_term_entry_t *bm25_find_or_insert(hl_bm25_index_t *idx, const char *term, int create) {
    if (idx->capacity == 0) {
        if (!create) return NULL;
        if (bm25_rehash(idx, 256) != HL_OK) return NULL;
    } else if (create && (idx->unique_terms + 1) * 10 >= idx->capacity * 7) {
        if (bm25_rehash(idx, idx->capacity * 2) != HL_OK) return NULL;
    }

    size_t len = strlen(term);
    uint64_t h = hl_hash_bytes(term, len);
    size_t mask = idx->capacity - 1;
    size_t pos = (size_t)(h & mask);

    while (idx->buckets[pos].occupied) {
        if (idx->buckets[pos].hash == h && strcmp(idx->buckets[pos].term, term) == 0) {
            return &idx->buckets[pos];
        }
        pos = (pos + 1) & mask;
    }

    if (!create) return NULL;

    char *dup = hl_strdup(term);
    if (!dup) return NULL;
    idx->buckets[pos].term = dup;
    idx->buckets[pos].hash = h;
    idx->buckets[pos].live_df = 0;
    idx->buckets[pos].postings = NULL;
    idx->buckets[pos].count = 0;
    idx->buckets[pos].capacity = 0;
    idx->buckets[pos].occupied = 1;
    idx->unique_terms++;
    return &idx->buckets[pos];
}

static hl_status_t term_push_posting(hl_term_entry_t *entry, uint32_t slot, uint32_t tf) {
    if (entry->count == entry->capacity) {
        size_t new_cap = entry->capacity ? entry->capacity * 2 : 4;
        hl_posting_t *np = (hl_posting_t *)realloc(entry->postings, new_cap * sizeof(hl_posting_t));
        if (!np) return HL_ERR_NOMEM;
        entry->postings = np;
        entry->capacity = new_cap;
    }
    entry->postings[entry->count].slot = slot;
    entry->postings[entry->count].tf = tf;
    entry->count++;
    entry->live_df++;
    return HL_OK;
}

hl_status_t hl_bm25_add_doc(hl_bm25_index_t *idx, uint32_t slot, const char *text, uint32_t *out_doc_len) {
    hl_token_list_t toks;
    hl_status_t st = hl_tokenize(text, &toks);
    if (st != HL_OK) return st;

    *out_doc_len = (uint32_t)toks.count;
    idx->total_doc_len += toks.count;

    if (toks.count > 0) {
        qsort(toks.tokens, toks.count, sizeof(char *), cmp_str_ptr);
        size_t i = 0;
        while (i < toks.count) {
            const char *term = toks.tokens[i];
            uint32_t tf = 1;
            while (i + tf < toks.count && strcmp(toks.tokens[i + tf], term) == 0) {
                tf++;
            }
            hl_term_entry_t *entry = bm25_find_or_insert(idx, term, 1);
            if (!entry) {
                hl_token_list_free(&toks);
                return HL_ERR_NOMEM;
            }
            st = term_push_posting(entry, slot, tf);
            if (st != HL_OK) {
                hl_token_list_free(&toks);
                return st;
            }
            i += tf;
        }
    }

    hl_token_list_free(&toks);
    return HL_OK;
}

void hl_bm25_remove_doc(hl_bm25_index_t *idx, const char *text, uint32_t doc_len) {
    if (idx->total_doc_len >= doc_len) {
        idx->total_doc_len -= doc_len;
    } else {
        idx->total_doc_len = 0;
    }

    if (!text || text[0] == '\0' || idx->capacity == 0) return;

    hl_token_list_t toks;
    if (hl_tokenize(text, &toks) != HL_OK) return;

    if (toks.count > 0) {
        qsort(toks.tokens, toks.count, sizeof(char *), cmp_str_ptr);
        size_t i = 0;
        while (i < toks.count) {
            const char *term = toks.tokens[i];
            size_t j = i + 1;
            while (j < toks.count && strcmp(toks.tokens[j], term) == 0) {
                j++;
            }
            hl_term_entry_t *entry = bm25_find_or_insert(idx, term, 0);
            if (entry && entry->live_df > 0) {
                entry->live_df--;
            }
            i = j;
        }
    }

    hl_token_list_free(&toks);
}

hl_status_t hl_bm25_score(
    const hl_db_t *db,
    const char *query,
    const uint8_t *pass_mask,
    double *scores_out
) {
    if (!query || query[0] == '\0' || db->live_count == 0 || db->bm25.capacity == 0) {
        return HL_OK;
    }

    hl_token_list_t toks;
    hl_status_t st = hl_tokenize(query, &toks);
    if (st != HL_OK) return st;
    if (toks.count == 0) {
        hl_token_list_free(&toks);
        return HL_OK;
    }

    qsort(toks.tokens, toks.count, sizeof(char *), cmp_str_ptr);

    const double k1 = 1.2;
    const double b = 0.75;
    double N = (double)db->live_count;
    double avgdl = db->bm25.total_doc_len > 0 ? ((double)db->bm25.total_doc_len / N) : 1.0;

    size_t i = 0;
    while (i < toks.count) {
        const char *term = toks.tokens[i];
        size_t j = i + 1;
        while (j < toks.count && strcmp(toks.tokens[j], term) == 0) {
            j++;
        }

        hl_term_entry_t *entry = bm25_find_or_insert((hl_bm25_index_t *)&db->bm25, term, 0);
        if (entry && entry->live_df > 0) {
            double df = (double)entry->live_df;
            double idf = log(1.0 + (N - df + 0.5) / (df + 0.5));
            if (idf > 0.0) {
                for (size_t p = 0; p < entry->count; p++) {
                    uint32_t slot = entry->postings[p].slot;
                    if (!db->docs[slot].alive) continue;
                    if (pass_mask && !pass_mask[slot]) continue;
                    double tf = (double)entry->postings[p].tf;
                    double dl = (double)db->docs[slot].doc_len;
                    double denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
                    scores_out[slot] += idf * (tf * (k1 + 1.0)) / denom;
                }
            }
        }
        i = j;
    }

    hl_token_list_free(&toks);
    return HL_OK;
}

/* ===== core/src/hl_filter.c ===== */
void hl_meta_owned_free(hl_meta_owned_t *meta, size_t count) {
    if (!meta) return;
    for (size_t i = 0; i < count; i++) {
        free(meta[i].key);
        if (meta[i].type == HL_META_STR) {
            free(meta[i].val.str_val);
        }
    }
    free(meta);
}

hl_status_t hl_meta_clone_to_owned(
    const hl_meta_entry_t *src,
    size_t count,
    hl_meta_owned_t **out_dst
) {
    *out_dst = NULL;
    if (!src || count == 0) return HL_OK;

    hl_meta_owned_t *dst = (hl_meta_owned_t *)calloc(count, sizeof(hl_meta_owned_t));
    if (!dst) return HL_ERR_NOMEM;

    for (size_t i = 0; i < count; i++) {
        if (!src[i].key) {
            hl_meta_owned_free(dst, count);
            return HL_ERR_INVALID_ARG;
        }
        dst[i].key = hl_strdup(src[i].key);
        if (!dst[i].key) {
            hl_meta_owned_free(dst, count);
            return HL_ERR_NOMEM;
        }
        dst[i].type = src[i].type;
        switch (src[i].type) {
            case HL_META_STR:
                dst[i].val.str_val = hl_strdup(src[i].val.str_val ? src[i].val.str_val : "");
                if (!dst[i].val.str_val) {
                    hl_meta_owned_free(dst, count);
                    return HL_ERR_NOMEM;
                }
                break;
            case HL_META_INT:
                dst[i].val.int_val = src[i].val.int_val;
                break;
            case HL_META_FLOAT:
                dst[i].val.float_val = src[i].val.float_val;
                break;
            case HL_META_BOOL:
                dst[i].val.bool_val = src[i].val.bool_val ? 1 : 0;
                break;
            default:
                hl_meta_owned_free(dst, count);
                return HL_ERR_INVALID_ARG;
        }
    }

    *out_dst = dst;
    return HL_OK;
}

void hl_meta_public_free(hl_meta_entry_t *meta, size_t count) {
    if (!meta) return;
    for (size_t i = 0; i < count; i++) {
        free((void *)meta[i].key);
        if (meta[i].type == HL_META_STR) {
            free((void *)meta[i].val.str_val);
        }
    }
    free(meta);
}

hl_status_t hl_meta_clone_to_public(
    const hl_meta_owned_t *src,
    size_t count,
    hl_meta_entry_t **out_dst
) {
    *out_dst = NULL;
    if (!src || count == 0) return HL_OK;

    hl_meta_entry_t *dst = (hl_meta_entry_t *)calloc(count, sizeof(hl_meta_entry_t));
    if (!dst) return HL_ERR_NOMEM;

    for (size_t i = 0; i < count; i++) {
        dst[i].key = hl_strdup(src[i].key);
        if (!dst[i].key) {
            hl_meta_public_free(dst, count);
            return HL_ERR_NOMEM;
        }
        dst[i].type = src[i].type;
        switch (src[i].type) {
            case HL_META_STR:
                dst[i].val.str_val = hl_strdup(src[i].val.str_val);
                if (!dst[i].val.str_val) {
                    hl_meta_public_free(dst, count);
                    return HL_ERR_NOMEM;
                }
                break;
            case HL_META_INT:
                dst[i].val.int_val = src[i].val.int_val;
                break;
            case HL_META_FLOAT:
                dst[i].val.float_val = src[i].val.float_val;
                break;
            case HL_META_BOOL:
                dst[i].val.bool_val = src[i].val.bool_val;
                break;
        }
    }

    *out_dst = dst;
    return HL_OK;
}

static int compare_meta_val(
    const hl_meta_owned_t *a,
    hl_meta_type_t b_type,
    const char *b_str,
    int64_t b_int,
    double b_flt,
    int b_bool,
    int *out_cmp
) {
    /* Return 1 if comparable, 0 if type mismatch */
    if (a->type == HL_META_STR && b_type == HL_META_STR) {
        *out_cmp = strcmp(a->val.str_val, b_str ? b_str : "");
        return 1;
    }
    if (a->type == HL_META_BOOL && b_type == HL_META_BOOL) {
        int av = a->val.bool_val ? 1 : 0;
        int bv = b_bool ? 1 : 0;
        *out_cmp = (av < bv) ? -1 : (av > bv ? 1 : 0);
        return 1;
    }
    if (a->type == HL_META_INT && b_type == HL_META_INT) {
        *out_cmp = (a->val.int_val < b_int) ? -1 : (a->val.int_val > b_int ? 1 : 0);
        return 1;
    }
    if ((a->type == HL_META_INT || a->type == HL_META_FLOAT) &&
        (b_type == HL_META_INT || b_type == HL_META_FLOAT)) {
        double av = (a->type == HL_META_INT) ? (double)a->val.int_val : a->val.float_val;
        double bv = (b_type == HL_META_INT) ? (double)b_int : b_flt;
        *out_cmp = (av < bv) ? -1 : (av > bv ? 1 : 0);
        return 1;
    }
    return 0;
}

static const hl_meta_owned_t *find_meta(const hl_doc_slot_t *doc, const char *key) {
    for (size_t i = 0; i < doc->meta_count; i++) {
        if (strcmp(doc->meta[i].key, key) == 0) {
            return &doc->meta[i];
        }
    }
    return NULL;
}

static char hl_ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + 32) : c;
}

static int hl_str_contains_ci(const char *haystack, const char *needle) {
    if (!haystack || !needle) return 0;
    size_t nlen = strlen(needle);
    if (nlen == 0) return 1;
    size_t hlen = strlen(haystack);
    if (nlen > hlen) return 0;
    for (size_t i = 0; i <= hlen - nlen; i++) {
        size_t j = 0;
        while (j < nlen && hl_ascii_lower(haystack[i + j]) == hl_ascii_lower(needle[j])) {
            j++;
        }
        if (j == nlen) return 1;
    }
    return 0;
}

int hl_doc_matches_filters(
    const hl_doc_slot_t *doc,
    const hl_filter_cond_t *filters,
    size_t filter_count
) {
    if (!filters || filter_count == 0) return 1;

    for (size_t i = 0; i < filter_count; i++) {
        const hl_filter_cond_t *f = &filters[i];
        const hl_meta_owned_t *m = find_meta(doc, f->key);

        if (f->op == HL_OP_EXISTS) {
            int want = f->val.bool_val ? 1 : 0;
            int has = m != NULL ? 1 : 0;
            if (has != want) return 0;
            continue;
        }

        if (!m) {
            if (f->op == HL_OP_NE) continue;
            return 0;
        }

        if (f->op == HL_OP_PREFIX) {
            if (m->type != HL_META_STR || f->type != HL_META_STR) return 0;
            const char *pfx = f->val.str_val ? f->val.str_val : "";
            size_t plen = strlen(pfx);
            if (strncmp(m->val.str_val, pfx, plen) != 0) return 0;
            continue;
        }

        if (f->op == HL_OP_CONTAINS) {
            if (m->type != HL_META_STR || f->type != HL_META_STR) return 0;
            if (!hl_str_contains_ci(m->val.str_val, f->val.str_val ? f->val.str_val : "")) return 0;
            continue;
        }

        if (f->op == HL_OP_IN) {
            int matched = 0;
            for (size_t j = 0; j < f->in_count; j++) {
                const hl_meta_entry_t *iv = &f->in_values[j];
                int cmp = 0;
                if (compare_meta_val(m, iv->type, iv->val.str_val, iv->val.int_val,
                                     iv->val.float_val, iv->val.bool_val, &cmp) && cmp == 0) {
                    matched = 1;
                    break;
                }
            }
            if (!matched) return 0;
            continue;
        }

        int cmp = 0;
        int ok = compare_meta_val(m, f->type, f->val.str_val, f->val.int_val,
                                  f->val.float_val, f->val.bool_val, &cmp);
        if (!ok) {
            if (f->op == HL_OP_NE) continue;
            return 0;
        }

        switch (f->op) {
            case HL_OP_EQ:  if (cmp != 0) return 0; break;
            case HL_OP_NE:  if (cmp == 0) return 0; break;
            case HL_OP_GT:  if (cmp <= 0) return 0; break;
            case HL_OP_GTE: if (cmp <  0) return 0; break;
            case HL_OP_LT:  if (cmp >= 0) return 0; break;
            case HL_OP_LTE: if (cmp >  0) return 0; break;
            default: return 0;
        }
    }

    return 1;
}

/* ===== core/src/hl_ivf.c ===== */
#include <math.h>

void hl_ivf_init(hl_ivf_index_t *ivf) {
    ivf->built = 0;
    ivf->nlist = 0;
    ivf->default_nprobe = 0;
    ivf->centroids = NULL;
    ivf->buckets = NULL;
}

void hl_ivf_free(hl_ivf_index_t *ivf) {
    if (!ivf) return;
    if (ivf->buckets) {
        for (uint32_t i = 0; i < ivf->nlist; i++) {
            free(ivf->buckets[i].slots);
        }
        free(ivf->buckets);
    }
    free(ivf->centroids);
    hl_ivf_init(ivf);
}

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    return x * 2685821657736338717ULL;
}

static double rand_unit(uint64_t *state) {
    return (double)(xorshift64(state) >> 11) * (1.0 / 9007199254740992.0);
}

static float slot_dot_centroid(const hl_db_t *db, uint32_t slot, const float *centroid) {
    if (db->quantize == HL_QUANT_F32) {
        return hl_dot_f32(centroid, db->vecs_f32 + (size_t)slot * db->dim, db->dim);
    }
    return hl_dot_f32_i8(centroid, db->vecs_i8 + (size_t)slot * db->dim,
                         db->vecs_i8_scale[slot], db->dim);
}

static void slot_extract_f32(const hl_db_t *db, uint32_t slot, float *dst) {
    if (db->quantize == HL_QUANT_F32) {
        memcpy(dst, db->vecs_f32 + (size_t)slot * db->dim, (size_t)db->dim * sizeof(float));
    } else {
        hl_vec_dequantize_i8(db->vecs_i8 + (size_t)slot * db->dim,
                             db->vecs_i8_scale[slot], dst, db->dim);
    }
}

static hl_status_t bucket_push(hl_ivf_bucket_t *b, uint32_t slot) {
    if (b->count == b->capacity) {
        size_t nc = b->capacity ? b->capacity * 2 : 16;
        uint32_t *ns = (uint32_t *)realloc(b->slots, nc * sizeof(uint32_t));
        if (!ns) return HL_ERR_NOMEM;
        b->slots = ns;
        b->capacity = nc;
    }
    b->slots[b->count++] = slot;
    return HL_OK;
}

static uint32_t nearest_centroid(const hl_db_t *db, uint32_t slot, const float *centroids, uint32_t nlist) {
    uint32_t best = 0;
    float best_sim = -2.0f;
    for (uint32_t c = 0; c < nlist; c++) {
        float sim = slot_dot_centroid(db, slot, centroids + (size_t)c * db->dim);
        if (sim > best_sim) {
            best_sim = sim;
            best = c;
        }
    }
    return best;
}

hl_status_t hl_ivf_build(hl_db_t *db, uint32_t nlist, uint32_t nprobe, uint32_t max_iters) {
    if (!db) return HL_ERR_INVALID_ARG;
    if (db->dim == 0) return HL_ERR_DIM_MISMATCH;

    /* Collect all alive vector slots */
    size_t n_vec = 0;
    for (size_t s = 0; s < db->doc_slots; s++) {
        if (db->docs[s].alive && db->docs[s].has_vec) n_vec++;
    }
    if (n_vec < 2) {
        hl_ivf_free(&db->ivf);
        return HL_OK;
    }

    uint32_t *vec_slots = (uint32_t *)malloc(n_vec * sizeof(uint32_t));
    if (!vec_slots) return HL_ERR_NOMEM;
    size_t idx = 0;
    for (size_t s = 0; s < db->doc_slots; s++) {
        if (db->docs[s].alive && db->docs[s].has_vec) {
            vec_slots[idx++] = (uint32_t)s;
        }
    }

    if (nlist == 0) {
        double root = sqrt((double)n_vec);
        nlist = (uint32_t)(root + 0.5);
        if (nlist < 4) nlist = 4;
        if (nlist > 1024) nlist = 1024;
    }
    if ((size_t)nlist > n_vec) nlist = (uint32_t)n_vec;
    if (nlist < 1) nlist = 1;

    if (nprobe == 0) {
        nprobe = nlist / 8;
        if (nprobe < 4) nprobe = 4;
    }
    if (nprobe > nlist) nprobe = nlist;
    if (max_iters == 0) max_iters = 12;

    /* Training sample cap keeps build fast on 100k+ vectors */
    size_t train_cap = (size_t)nlist * 32;
    if (train_cap < 4096) train_cap = 4096;
    if (train_cap > n_vec) train_cap = n_vec;

    uint64_t rng = 0x9E3779B97F4A7C15ULL ^ (uint64_t)n_vec;
    uint32_t *train_slots = (uint32_t *)malloc(train_cap * sizeof(uint32_t));
    if (!train_slots) {
        free(vec_slots);
        return HL_ERR_NOMEM;
    }

    if (train_cap == n_vec) {
        memcpy(train_slots, vec_slots, n_vec * sizeof(uint32_t));
    } else {
        /* Uniform stride + jitter sampling */
        double step = (double)n_vec / (double)train_cap;
        for (size_t i = 0; i < train_cap; i++) {
            size_t base = (size_t)((double)i * step);
            size_t j = base + (size_t)(xorshift64(&rng) % (step >= 1.0 ? (uint64_t)step : 1ULL));
            if (j >= n_vec) j = n_vec - 1;
            train_slots[i] = vec_slots[j];
        }
    }

    uint32_t dim = db->dim;
    float *centroids = (float *)calloc((size_t)nlist * dim, sizeof(float));
    double *min_dist = (double *)malloc(train_cap * sizeof(double));
    float *tmp_vec = (float *)malloc(dim * sizeof(float));
    float *accum = (float *)calloc((size_t)nlist * dim, sizeof(float));
    uint32_t *counts = (uint32_t *)calloc(nlist, sizeof(uint32_t));
    hl_ivf_bucket_t *buckets = (hl_ivf_bucket_t *)calloc(nlist, sizeof(hl_ivf_bucket_t));

    if (!centroids || !min_dist || !tmp_vec || !accum || !counts || !buckets) {
        free(vec_slots); free(train_slots); free(centroids);
        free(min_dist); free(tmp_vec); free(accum); free(counts); free(buckets);
        return HL_ERR_NOMEM;
    }

    /* K-means++ initialization on training sample */
    size_t first = (size_t)(xorshift64(&rng) % train_cap);
    slot_extract_f32(db, train_slots[first], centroids);
    hl_vec_normalize(centroids, centroids, dim);

    for (size_t i = 0; i < train_cap; i++) {
        float sim = slot_dot_centroid(db, train_slots[i], centroids);
        double d = 1.0 - (double)sim;
        min_dist[i] = d > 0.0 ? d * d : 0.0;
    }

    for (uint32_t c = 1; c < nlist; c++) {
        double total = 0.0;
        for (size_t i = 0; i < train_cap; i++) total += min_dist[i];

        size_t chosen = (size_t)(xorshift64(&rng) % train_cap);
        if (total > 1e-12) {
            double r = rand_unit(&rng) * total;
            double acc = 0.0;
            for (size_t i = 0; i < train_cap; i++) {
                acc += min_dist[i];
                if (acc >= r) {
                    chosen = i;
                    break;
                }
            }
        }

        float *cptr = centroids + (size_t)c * dim;
        slot_extract_f32(db, train_slots[chosen], cptr);
        hl_vec_normalize(cptr, cptr, dim);

        for (size_t i = 0; i < train_cap; i++) {
            float sim = slot_dot_centroid(db, train_slots[i], cptr);
            double d = 1.0 - (double)sim;
            double d2 = d > 0.0 ? d * d : 0.0;
            if (d2 < min_dist[i]) min_dist[i] = d2;
        }
    }

    /* Lloyd K-means iterations */
    for (uint32_t iter = 0; iter < max_iters; iter++) {
        memset(accum, 0, (size_t)nlist * dim * sizeof(float));
        memset(counts, 0, nlist * sizeof(uint32_t));

        for (size_t i = 0; i < train_cap; i++) {
            uint32_t slot = train_slots[i];
            uint32_t best = nearest_centroid(db, slot, centroids, nlist);
            slot_extract_f32(db, slot, tmp_vec);
            float *dst = accum + (size_t)best * dim;
            for (uint32_t d = 0; d < dim; d++) dst[d] += tmp_vec[d];
            counts[best]++;
        }

        for (uint32_t c = 0; c < nlist; c++) {
            if (counts[c] > 0) {
                hl_vec_normalize(accum + (size_t)c * dim, centroids + (size_t)c * dim, dim);
            }
        }
    }

    /* Assign all live vector slots to inverted buckets */
    hl_status_t st = HL_OK;
    for (size_t i = 0; i < n_vec; i++) {
        uint32_t slot = vec_slots[i];
        uint32_t best = nearest_centroid(db, slot, centroids, nlist);
        st = bucket_push(&buckets[best], slot);
        if (st != HL_OK) break;
    }

    free(vec_slots);
    free(train_slots);
    free(min_dist);
    free(tmp_vec);
    free(accum);
    free(counts);

    if (st != HL_OK) {
        for (uint32_t i = 0; i < nlist; i++) free(buckets[i].slots);
        free(buckets);
        free(centroids);
        return st;
    }

    hl_ivf_free(&db->ivf);
    db->ivf.built = 1;
    db->ivf.nlist = nlist;
    db->ivf.default_nprobe = nprobe;
    db->ivf.centroids = centroids;
    db->ivf.buckets = buckets;
    return HL_OK;
}

hl_status_t hl_ivf_restore(hl_db_t *db, uint32_t nlist, uint32_t nprobe, const float *centroids) {
    if (!db || db->dim == 0 || nlist == 0 || !centroids) return HL_ERR_INVALID_ARG;
    if (nprobe == 0) nprobe = 1;
    if (nprobe > nlist) nprobe = nlist;

    float *c_copy = (float *)malloc((size_t)nlist * db->dim * sizeof(float));
    hl_ivf_bucket_t *buckets = (hl_ivf_bucket_t *)calloc(nlist, sizeof(hl_ivf_bucket_t));
    if (!c_copy || !buckets) {
        free(c_copy);
        free(buckets);
        return HL_ERR_NOMEM;
    }
    memcpy(c_copy, centroids, (size_t)nlist * db->dim * sizeof(float));

    hl_status_t st = HL_OK;
    for (size_t s = 0; s < db->doc_slots; s++) {
        if (!db->docs[s].alive || !db->docs[s].has_vec) continue;
        uint32_t best = nearest_centroid(db, (uint32_t)s, c_copy, nlist);
        st = bucket_push(&buckets[best], (uint32_t)s);
        if (st != HL_OK) break;
    }

    if (st != HL_OK) {
        for (uint32_t i = 0; i < nlist; i++) free(buckets[i].slots);
        free(buckets);
        free(c_copy);
        return st;
    }

    hl_ivf_free(&db->ivf);
    db->ivf.built = 1;
    db->ivf.nlist = nlist;
    db->ivf.default_nprobe = nprobe;
    db->ivf.centroids = c_copy;
    db->ivf.buckets = buckets;
    return HL_OK;
}

hl_status_t hl_ivf_add_slot(hl_db_t *db, uint32_t slot) {
    if (!db || !db->ivf.built || !db->docs[slot].has_vec || db->dim == 0) return HL_OK;
    uint32_t best = nearest_centroid(db, slot, db->ivf.centroids, db->ivf.nlist);
    return bucket_push(&db->ivf.buckets[best], slot);
}

typedef struct {
    uint32_t cid;
    float sim;
} hl_centroid_score_t;

static int cmp_centroid_desc(const void *a, const void *b) {
    float sa = ((const hl_centroid_score_t *)a)->sim;
    float sb = ((const hl_centroid_score_t *)b)->sim;
    return (sb > sa) ? 1 : (sb < sa ? -1 : 0);
}

hl_status_t hl_ivf_score(
    const hl_db_t *db,
    const float *q_unit,
    const uint8_t *pass_mask,
    uint32_t nprobe,
    double *vec_scores,
    uint8_t *has_vec_score
) {
    const hl_ivf_index_t *ivf = &db->ivf;
    uint32_t k_probe = nprobe > 0 ? nprobe : ivf->default_nprobe;
    if (k_probe > ivf->nlist) k_probe = ivf->nlist;
    if (k_probe < 1) k_probe = 1;

    hl_centroid_score_t *cs = (hl_centroid_score_t *)malloc(ivf->nlist * sizeof(hl_centroid_score_t));
    if (!cs) return HL_ERR_NOMEM;

    for (uint32_t c = 0; c < ivf->nlist; c++) {
        cs[c].cid = c;
        cs[c].sim = hl_dot_f32(q_unit, ivf->centroids + (size_t)c * db->dim, db->dim);
    }
    qsort(cs, ivf->nlist, sizeof(hl_centroid_score_t), cmp_centroid_desc);

    for (uint32_t i = 0; i < k_probe; i++) {
        const hl_ivf_bucket_t *b = &ivf->buckets[cs[i].cid];
        for (size_t j = 0; j < b->count; j++) {
            uint32_t s = b->slots[j];
            if (s >= db->doc_slots) continue;
            if (!db->docs[s].alive || !db->docs[s].has_vec) continue;
            if (pass_mask && !pass_mask[s]) continue;
            float sim = (db->quantize == HL_QUANT_F32)
                ? hl_dot_f32(q_unit, db->vecs_f32 + (size_t)s * db->dim, db->dim)
                : hl_dot_f32_i8(q_unit, db->vecs_i8 + (size_t)s * db->dim,
                                db->vecs_i8_scale[s], db->dim);
            vec_scores[s] = (double)sim;
            has_vec_score[s] = 1;
        }
    }

    free(cs);
    return HL_OK;
}

/* ===== core/src/hl_storage.c ===== */
#ifndef _WIN32
#endif


#ifdef _WIN32
#include <io.h>
#include <windows.h>
#else
#include <sys/types.h>
#include <unistd.h>
#endif

#define HL_MAGIC "HBLITE01"
#define HL_FORMAT_VERSION 1U
#define HL_HEADER_SIZE 32U

#define HL_REC_UPSERT 1U
#define HL_REC_DELETE 2U
#define HL_REC_IVF 3U
#define HL_REC_IVF_DROP 4U

/* ---------- CRC32 (IEEE 802.3) ---------- */
uint32_t hl_crc32(const void *data, size_t len) {
    static uint32_t table[256];
    static int initialized = 0;
    if (!initialized) {
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t c = i;
            for (int k = 0; k < 8; k++) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            table[i] = c;
        }
        initialized = 1;
    }
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++) {
        crc = table[(crc ^ p[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

/* ---------- Little-endian pack/unpack helpers ---------- */
static void put_u16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static void put_u64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = (uint8_t)((v >> (i * 8)) & 0xFFU);
    }
}

static uint16_t get_u16(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t get_u64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= ((uint64_t)p[i] << (i * 8));
    }
    return v;
}

static void put_f32(uint8_t *p, float f) {
    uint32_t u = 0;
    memcpy(&u, &f, 4);
    put_u32(p, u);
}

static float get_f32(const uint8_t *p) {
    uint32_t u = get_u32(p);
    float f = 0.0f;
    memcpy(&f, &u, 4);
    return f;
}

static void put_f64(uint8_t *p, double d) {
    uint64_t u = 0;
    memcpy(&u, &d, 8);
    put_u64(p, u);
}

static double get_f64(const uint8_t *p) {
    uint64_t u = get_u64(p);
    double d = 0.0;
    memcpy(&d, &u, 8);
    return d;
}

/* Dynamic byte buffer */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} hl_buf_t;

static int buf_reserve(hl_buf_t *b, size_t extra) {
    if (b->len + extra <= b->cap) return 1;
    size_t new_cap = b->cap ? b->cap * 2 : 256;
    while (new_cap < b->len + extra) new_cap *= 2;
    uint8_t *nd = (uint8_t *)realloc(b->data, new_cap);
    if (!nd) return 0;
    b->data = nd;
    b->cap = new_cap;
    return 1;
}

static int buf_write(hl_buf_t *b, const void *src, size_t n) {
    if (!buf_reserve(b, n)) return 0;
    if (n > 0) memcpy(b->data + b->len, src, n);
    b->len += n;
    return 1;
}

static int buf_write_u8(hl_buf_t *b, uint8_t v) { return buf_write(b, &v, 1); }

static int buf_write_u16(hl_buf_t *b, uint16_t v) {
    uint8_t tmp[2];
    put_u16(tmp, v);
    return buf_write(b, tmp, 2);
}

static int buf_write_u32(hl_buf_t *b, uint32_t v) {
    uint8_t tmp[4];
    put_u32(tmp, v);
    return buf_write(b, tmp, 4);
}

static int buf_write_i64(hl_buf_t *b, int64_t v) {
    uint8_t tmp[8];
    put_u64(tmp, (uint64_t)v);
    return buf_write(b, tmp, 8);
}

static int buf_write_f32(hl_buf_t *b, float v) {
    uint8_t tmp[4];
    put_f32(tmp, v);
    return buf_write(b, tmp, 4);
}

static int buf_write_f64(hl_buf_t *b, double v) {
    uint8_t tmp[8];
    put_f64(tmp, v);
    return buf_write(b, tmp, 8);
}

static hl_status_t write_header(FILE *fp, uint32_t dim, hl_quant_t quantize) {
    uint8_t hdr[HL_HEADER_SIZE];
    memset(hdr, 0, sizeof(hdr));
    memcpy(hdr, HL_MAGIC, 8);
    put_u32(hdr + 8, HL_FORMAT_VERSION);
    put_u32(hdr + 12, dim);
    put_u32(hdr + 16, (uint32_t)quantize);
    put_u32(hdr + 20, 0U);
    if (fwrite(hdr, 1, HL_HEADER_SIZE, fp) != HL_HEADER_SIZE) return HL_ERR_IO;
    if (fflush(fp) != 0) return HL_ERR_IO;
    return HL_OK;
}

static hl_status_t write_record(FILE *fp, uint8_t rec_type, const uint8_t *payload, size_t payload_len, int do_flush) {
    uint8_t frame[9];
    frame[0] = rec_type;
    put_u32(frame + 1, (uint32_t)payload_len);

    /* CRC over [rec_type][payload_len][payload] */
    uint8_t *crc_buf = (uint8_t *)malloc(5 + payload_len);
    if (!crc_buf) return HL_ERR_NOMEM;
    memcpy(crc_buf, frame, 5);
    if (payload_len > 0) memcpy(crc_buf + 5, payload, payload_len);
    uint32_t crc = hl_crc32(crc_buf, 5 + payload_len);
    free(crc_buf);

    put_u32(frame + 5, crc);

    if (fwrite(frame, 1, 9, fp) != 9) return HL_ERR_IO;
    if (payload_len > 0 && fwrite(payload, 1, payload_len, fp) != payload_len) return HL_ERR_IO;
    if (do_flush && fflush(fp) != 0) return HL_ERR_IO;
    return HL_OK;
}

static hl_status_t serialize_ivf(const hl_db_t *db, hl_buf_t *b) {
    if (!db->ivf.built || db->dim == 0) return HL_OK;
    if (!buf_write_u32(b, db->ivf.nlist)) return HL_ERR_NOMEM;
    if (!buf_write_u32(b, db->ivf.default_nprobe)) return HL_ERR_NOMEM;
    size_t total = (size_t)db->ivf.nlist * db->dim;
    for (size_t i = 0; i < total; i++) {
        if (!buf_write_f32(b, db->ivf.centroids[i])) return HL_ERR_NOMEM;
    }
    return HL_OK;
}

static hl_status_t serialize_upsert_slot(const hl_db_t *db, uint32_t slot, hl_buf_t *b) {
    const hl_doc_slot_t *doc = &db->docs[slot];
    size_t id_len = strlen(doc->id);
    size_t text_len = strlen(doc->text);

    if (!buf_write_f64(b, doc->timestamp)) return HL_ERR_NOMEM;
    if (!buf_write_u32(b, (uint32_t)id_len) || !buf_write(b, doc->id, id_len)) return HL_ERR_NOMEM;
    if (!buf_write_u32(b, (uint32_t)text_len) || !buf_write(b, doc->text, text_len)) return HL_ERR_NOMEM;
    if (!buf_write_u8(b, doc->has_vec)) return HL_ERR_NOMEM;

    if (doc->has_vec && db->dim > 0) {
        if (db->quantize == HL_QUANT_F32) {
            const float *v = db->vecs_f32 + (size_t)slot * db->dim;
            for (uint32_t i = 0; i < db->dim; i++) {
                if (!buf_write_f32(b, v[i])) return HL_ERR_NOMEM;
            }
        } else {
            if (!buf_write_f32(b, db->vecs_i8_scale[slot])) return HL_ERR_NOMEM;
            const int8_t *v = db->vecs_i8 + (size_t)slot * db->dim;
            if (!buf_write(b, v, db->dim)) return HL_ERR_NOMEM;
        }
    }

    if (!buf_write_u32(b, (uint32_t)doc->meta_count)) return HL_ERR_NOMEM;
    for (size_t i = 0; i < doc->meta_count; i++) {
        const hl_meta_owned_t *m = &doc->meta[i];
        size_t klen = strlen(m->key);
        if (!buf_write_u16(b, (uint16_t)klen) || !buf_write(b, m->key, klen)) return HL_ERR_NOMEM;
        if (!buf_write_u8(b, (uint8_t)m->type)) return HL_ERR_NOMEM;
        switch (m->type) {
            case HL_META_STR: {
                size_t vlen = strlen(m->val.str_val);
                if (!buf_write_u32(b, (uint32_t)vlen) || !buf_write(b, m->val.str_val, vlen))
                    return HL_ERR_NOMEM;
                break;
            }
            case HL_META_INT:
                if (!buf_write_i64(b, m->val.int_val)) return HL_ERR_NOMEM;
                break;
            case HL_META_FLOAT:
                if (!buf_write_f64(b, m->val.float_val)) return HL_ERR_NOMEM;
                break;
            case HL_META_BOOL:
                if (!buf_write_u8(b, (uint8_t)(m->val.bool_val ? 1 : 0))) return HL_ERR_NOMEM;
                break;
        }
    }
    return HL_OK;
}

static void truncate_file_at(FILE *fp, long pos) {
    fflush(fp);
#ifdef _WIN32
    _chsize_s(_fileno(fp), pos);
#else
    if (ftruncate(fileno(fp), (off_t)pos) != 0) {
        /* ignore */
    }
#endif
    fseek(fp, pos, SEEK_SET);
}

static hl_status_t replay_upsert(hl_db_t *db, const uint8_t *buf, size_t len) {
    size_t off = 0;
    if (off + 8 > len) return HL_ERR_CORRUPT;
    double ts = get_f64(buf + off); off += 8;

    if (off + 4 > len) return HL_ERR_CORRUPT;
    uint32_t id_len = get_u32(buf + off); off += 4;
    if (off + id_len > len) return HL_ERR_CORRUPT;
    char *id = hl_strndup((const char *)(buf + off), id_len);
    if (!id) return HL_ERR_NOMEM;
    off += id_len;

    if (off + 4 > len) { free(id); return HL_ERR_CORRUPT; }
    uint32_t text_len = get_u32(buf + off); off += 4;
    if (off + text_len > len) { free(id); return HL_ERR_CORRUPT; }
    char *text = hl_strndup((const char *)(buf + off), text_len);
    if (!text) { free(id); return HL_ERR_NOMEM; }
    off += text_len;

    if (off + 1 > len) { free(id); free(text); return HL_ERR_CORRUPT; }
    int has_vec = buf[off++];

    float *vec_f32 = NULL;
    int8_t *vec_i8 = NULL;
    float vec_scale = 0.0f;

    if (has_vec && db->dim > 0) {
        if (db->quantize == HL_QUANT_F32) {
            if (off + (size_t)db->dim * 4 > len) { free(id); free(text); return HL_ERR_CORRUPT; }
            vec_f32 = (float *)malloc((size_t)db->dim * sizeof(float));
            if (!vec_f32) { free(id); free(text); return HL_ERR_NOMEM; }
            for (uint32_t i = 0; i < db->dim; i++) {
                vec_f32[i] = get_f32(buf + off);
                off += 4;
            }
        } else {
            if (off + 4 + (size_t)db->dim > len) { free(id); free(text); return HL_ERR_CORRUPT; }
            vec_scale = get_f32(buf + off); off += 4;
            vec_i8 = (int8_t *)malloc(db->dim);
            if (!vec_i8) { free(id); free(text); return HL_ERR_NOMEM; }
            memcpy(vec_i8, buf + off, db->dim);
            off += db->dim;
        }
    }

    if (off + 4 > len) { free(id); free(text); free(vec_f32); free(vec_i8); return HL_ERR_CORRUPT; }
    uint32_t meta_count = get_u32(buf + off); off += 4;

    hl_meta_entry_t *meta = NULL;
    if (meta_count > 0) {
        meta = (hl_meta_entry_t *)calloc(meta_count, sizeof(hl_meta_entry_t));
        if (!meta) { free(id); free(text); free(vec_f32); free(vec_i8); return HL_ERR_NOMEM; }
    }

    hl_status_t st = HL_OK;
    for (uint32_t i = 0; i < meta_count; i++) {
        if (off + 2 > len) { st = HL_ERR_CORRUPT; break; }
        uint16_t klen = get_u16(buf + off); off += 2;
        if (off + klen + 1 > len) { st = HL_ERR_CORRUPT; break; }
        meta[i].key = hl_strndup((const char *)(buf + off), klen);
        off += klen;
        meta[i].type = (hl_meta_type_t)buf[off++];
        if (!meta[i].key) { st = HL_ERR_NOMEM; break; }

        switch (meta[i].type) {
            case HL_META_STR: {
                if (off + 4 > len) { st = HL_ERR_CORRUPT; break; }
                uint32_t vlen = get_u32(buf + off); off += 4;
                if (off + vlen > len) { st = HL_ERR_CORRUPT; break; }
                meta[i].val.str_val = hl_strndup((const char *)(buf + off), vlen);
                off += vlen;
                if (!meta[i].val.str_val) st = HL_ERR_NOMEM;
                break;
            }
            case HL_META_INT:
                if (off + 8 > len) { st = HL_ERR_CORRUPT; break; }
                meta[i].val.int_val = (int64_t)get_u64(buf + off); off += 8;
                break;
            case HL_META_FLOAT:
                if (off + 8 > len) { st = HL_ERR_CORRUPT; break; }
                meta[i].val.float_val = get_f64(buf + off); off += 8;
                break;
            case HL_META_BOOL:
                if (off + 1 > len) { st = HL_ERR_CORRUPT; break; }
                meta[i].val.bool_val = buf[off++] ? 1 : 0;
                break;
            default:
                st = HL_ERR_CORRUPT;
                break;
        }
        if (st != HL_OK) break;
    }

    if (st == HL_OK) {
        uint32_t slot = 0;
        st = hl_engine_apply_upsert(db, id, text, has_vec, vec_f32, vec_i8, vec_scale,
                                    meta, meta_count, ts, &slot);
    }

    hl_meta_public_free(meta, meta_count);
    free(vec_f32);
    free(vec_i8);
    free(id);
    free(text);
    return st;
}

static hl_status_t replay_delete(hl_db_t *db, const uint8_t *buf, size_t len) {
    if (len < 4) return HL_ERR_CORRUPT;
    uint32_t id_len = get_u32(buf);
    if (4 + id_len > len) return HL_ERR_CORRUPT;
    char *id = hl_strndup((const char *)(buf + 4), id_len);
    if (!id) return HL_ERR_NOMEM;
    int deleted = 0;
    hl_status_t st = hl_engine_apply_delete(db, id, &deleted);
    free(id);
    return st;
}

static hl_status_t replay_ivf(hl_db_t *db, const uint8_t *buf, size_t len) {
    if (len < 8 || db->dim == 0) return HL_ERR_CORRUPT;
    uint32_t nlist = get_u32(buf);
    uint32_t nprobe = get_u32(buf + 4);
    size_t total = (size_t)nlist * db->dim;
    if (8 + total * 4 != len) return HL_ERR_CORRUPT;
    float *centroids = (float *)malloc(total * sizeof(float));
    if (!centroids) return HL_ERR_NOMEM;
    size_t off = 8;
    for (size_t i = 0; i < total; i++) {
        centroids[i] = get_f32(buf + off);
        off += 4;
    }
    hl_status_t st = hl_ivf_restore(db, nlist, nprobe, centroids);
    free(centroids);
    return st;
}

hl_status_t hl_storage_open_and_replay(hl_db_t *db) {
    if (!db->path) return HL_OK; /* :memory: */

    FILE *fp = fopen(db->path, "r+b");
    if (!fp) {
        fp = fopen(db->path, "w+b");
        if (!fp) return HL_ERR_IO;
        hl_status_t st = write_header(fp, db->dim, db->quantize);
        if (st != HL_OK) { fclose(fp); return st; }
        db->fp = fp;
        return HL_OK;
    }

    fseek(fp, 0, SEEK_END);
    long fsize = ftell(fp);
    if (fsize == 0) {
        fseek(fp, 0, SEEK_SET);
        hl_status_t st = write_header(fp, db->dim, db->quantize);
        if (st != HL_OK) { fclose(fp); return st; }
        db->fp = fp;
        return HL_OK;
    }

    if (fsize < (long)HL_HEADER_SIZE) {
        fclose(fp);
        return HL_ERR_CORRUPT;
    }

    fseek(fp, 0, SEEK_SET);
    uint8_t hdr[HL_HEADER_SIZE];
    if (fread(hdr, 1, HL_HEADER_SIZE, fp) != HL_HEADER_SIZE) {
        fclose(fp);
        return HL_ERR_IO;
    }
    if (memcmp(hdr, HL_MAGIC, 8) != 0) {
        fclose(fp);
        return HL_ERR_CORRUPT;
    }
    uint32_t ver = get_u32(hdr + 8);
    uint32_t file_dim = get_u32(hdr + 12);
    uint32_t file_quant = get_u32(hdr + 16);
    if (ver != HL_FORMAT_VERSION) {
        fclose(fp);
        return HL_ERR_CORRUPT;
    }
    if (db->dim != 0 && db->dim != file_dim) {
        fclose(fp);
        return HL_ERR_DIM_MISMATCH;
    }
    db->dim = file_dim;
    db->quantize = (hl_quant_t)file_quant;

    /* Replay WAL records; truncate partial/corrupt trailing record cleanly */
    long last_good = HL_HEADER_SIZE;
    for (;;) {
        uint8_t frame[9];
        size_t n = fread(frame, 1, 9, fp);
        if (n == 0) break;
        if (n < 9) {
            truncate_file_at(fp, last_good);
            break;
        }
        uint8_t rec_type = frame[0];
        uint32_t plen = get_u32(frame + 1);
        uint32_t expected_crc = get_u32(frame + 5);

        uint8_t *check_buf = (uint8_t *)malloc(5 + (size_t)plen);
        if (!check_buf) { fclose(fp); return HL_ERR_NOMEM; }
        memcpy(check_buf, frame, 5);
        size_t got = (plen > 0) ? fread(check_buf + 5, 1, plen, fp) : 0;
        if (got < plen) {
            free(check_buf);
            truncate_file_at(fp, last_good);
            break;
        }

        uint32_t actual_crc = hl_crc32(check_buf, 5 + (size_t)plen);
        if (actual_crc != expected_crc) {
            free(check_buf);
            truncate_file_at(fp, last_good);
            break;
        }

        hl_status_t st = HL_OK;
        if (rec_type == HL_REC_UPSERT) {
            st = replay_upsert(db, check_buf + 5, plen);
        } else if (rec_type == HL_REC_DELETE) {
            st = replay_delete(db, check_buf + 5, plen);
        } else if (rec_type == HL_REC_IVF) {
            st = replay_ivf(db, check_buf + 5, plen);
        } else if (rec_type == HL_REC_IVF_DROP) {
            hl_ivf_free(&db->ivf);
            st = HL_OK;
        } else {
            free(check_buf);
            truncate_file_at(fp, last_good);
            break;
        }
        free(check_buf);
        if (st != HL_OK) {
            fclose(fp);
            return st;
        }
        last_good = ftell(fp);
    }

    fseek(fp, 0, SEEK_END);
    db->fp = fp;
    return HL_OK;
}

hl_status_t hl_storage_append_upsert(hl_db_t *db, uint32_t slot) {
    if (!db->fp) return HL_OK;
    hl_buf_t b = {0};
    hl_status_t st = serialize_upsert_slot(db, slot, &b);
    if (st == HL_OK) {
        fseek(db->fp, 0, SEEK_END);
        st = write_record(db->fp, HL_REC_UPSERT, b.data, b.len, !db->in_batch);
    }
    free(b.data);
    return st;
}

hl_status_t hl_storage_append_delete(hl_db_t *db, const char *id) {
    if (!db->fp) return HL_OK;
    hl_buf_t b = {0};
    size_t id_len = strlen(id);
    hl_status_t st = HL_OK;
    if (!buf_write_u32(&b, (uint32_t)id_len) || !buf_write(&b, id, id_len)) {
        st = HL_ERR_NOMEM;
    } else {
        fseek(db->fp, 0, SEEK_END);
        st = write_record(db->fp, HL_REC_DELETE, b.data, b.len, !db->in_batch);
    }
    free(b.data);
    return st;
}

hl_status_t hl_storage_append_ivf(hl_db_t *db) {
    if (!db->fp || !db->ivf.built) return HL_OK;
    hl_buf_t b = {0};
    hl_status_t st = serialize_ivf(db, &b);
    if (st == HL_OK) {
        fseek(db->fp, 0, SEEK_END);
        st = write_record(db->fp, HL_REC_IVF, b.data, b.len, !db->in_batch);
    }
    free(b.data);
    return st;
}

hl_status_t hl_storage_append_ivf_drop(hl_db_t *db) {
    if (!db->fp) return HL_OK;
    fseek(db->fp, 0, SEEK_END);
    return write_record(db->fp, HL_REC_IVF_DROP, NULL, 0, !db->in_batch);
}

hl_status_t hl_storage_flush(hl_db_t *db) {
    if (!db->fp) return HL_OK;
    return fflush(db->fp) == 0 ? HL_OK : HL_ERR_IO;
}

hl_status_t hl_storage_compact(hl_db_t *db) {
    if (!db->path) return HL_OK;

    size_t plen = strlen(db->path);
    char *tmp_path = (char *)malloc(plen + 8);
    if (!tmp_path) return HL_ERR_NOMEM;
    snprintf(tmp_path, plen + 8, "%s.tmp", db->path);

    FILE *tfp = fopen(tmp_path, "w+b");
    if (!tfp) {
        free(tmp_path);
        return HL_ERR_IO;
    }

    hl_status_t st = write_header(tfp, db->dim, db->quantize);
    if (st == HL_OK) {
        hl_buf_t b = {0};
        for (size_t s = 0; s < db->doc_slots; s++) {
            if (!db->docs[s].alive) continue;
            b.len = 0;
            st = serialize_upsert_slot(db, (uint32_t)s, &b);
            if (st != HL_OK) break;
            st = write_record(tfp, HL_REC_UPSERT, b.data, b.len, 0);
            if (st != HL_OK) break;
        }
        if (st == HL_OK && db->ivf.built) {
            b.len = 0;
            st = serialize_ivf(db, &b);
            if (st == HL_OK) {
                st = write_record(tfp, HL_REC_IVF, b.data, b.len, 0);
            }
        }
        if (st == HL_OK && fflush(tfp) != 0) {
            st = HL_ERR_IO;
        }
        free(b.data);
    }

    fclose(tfp);
    if (st != HL_OK) {
        remove(tmp_path);
        free(tmp_path);
        return st;
    }

    if (db->fp) {
        fclose(db->fp);
        db->fp = NULL;
    }

#ifdef _WIN32
    if (!MoveFileExA(tmp_path, db->path, MOVEFILE_REPLACE_EXISTING)) {
        remove(tmp_path);
        free(tmp_path);
        db->fp = fopen(db->path, "r+b");
        return HL_ERR_IO;
    }
#else
    if (rename(tmp_path, db->path) != 0) {
        remove(tmp_path);
        free(tmp_path);
        db->fp = fopen(db->path, "r+b");
        return HL_ERR_IO;
    }
#endif

    free(tmp_path);
    db->fp = fopen(db->path, "r+b");
    if (!db->fp) return HL_ERR_IO;
    fseek(db->fp, 0, SEEK_END);
    return HL_OK;
}

size_t hl_storage_file_size(const hl_db_t *db) {
    if (!db->fp) return 0;
    long cur = ftell(db->fp);
    fseek(db->fp, 0, SEEK_END);
    long end = ftell(db->fp);
    if (cur >= 0) fseek(db->fp, cur, SEEK_SET);
    return end > 0 ? (size_t)end : 0;
}

/* ===== core/src/hl_engine.c ===== */
#include <math.h>
#include <time.h>

/* ---------- ID -> Slot Hash Map ---------- */
static void id_map_free(hl_id_map_t *m) {
    if (!m) return;
    for (size_t i = 0; i < m->capacity; i++) {
        if (m->entries[i].state == 1) {
            free(m->entries[i].key);
        }
    }
    free(m->entries);
    m->entries = NULL;
    m->capacity = 0;
    m->count = 0;
    m->tombstones = 0;
}

static hl_status_t id_map_rehash(hl_id_map_t *m, size_t new_cap) {
    hl_id_entry_t *ne = (hl_id_entry_t *)calloc(new_cap, sizeof(hl_id_entry_t));
    if (!ne) return HL_ERR_NOMEM;
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < m->capacity; i++) {
        if (m->entries[i].state != 1) continue;
        size_t pos = (size_t)(m->entries[i].hash & mask);
        while (ne[pos].state == 1) pos = (pos + 1) & mask;
        ne[pos] = m->entries[i];
    }
    free(m->entries);
    m->entries = ne;
    m->capacity = new_cap;
    m->tombstones = 0;
    return HL_OK;
}

static int id_map_get(const hl_id_map_t *m, const char *key, uint32_t *out_slot) {
    if (m->capacity == 0) return 0;
    uint64_t h = hl_hash_bytes(key, strlen(key));
    size_t mask = m->capacity - 1;
    size_t pos = (size_t)(h & mask);
    while (m->entries[pos].state != 0) {
        if (m->entries[pos].state == 1 &&
            m->entries[pos].hash == h &&
            strcmp(m->entries[pos].key, key) == 0) {
            *out_slot = m->entries[pos].slot;
            return 1;
        }
        pos = (pos + 1) & mask;
    }
    return 0;
}

static hl_status_t id_map_set(hl_id_map_t *m, const char *key, uint32_t slot) {
    if (m->capacity == 0) {
        hl_status_t st = id_map_rehash(m, 128);
        if (st != HL_OK) return st;
    } else if ((m->count + m->tombstones + 1) * 10 >= m->capacity * 7) {
        size_t next = (m->count * 2 >= m->capacity) ? m->capacity * 2 : m->capacity;
        hl_status_t st = id_map_rehash(m, next);
        if (st != HL_OK) return st;
    }

    uint64_t h = hl_hash_bytes(key, strlen(key));
    size_t mask = m->capacity - 1;
    size_t pos = (size_t)(h & mask);
    size_t first_tomb = (size_t)-1;

    while (m->entries[pos].state != 0) {
        if (m->entries[pos].state == 1) {
            if (m->entries[pos].hash == h && strcmp(m->entries[pos].key, key) == 0) {
                m->entries[pos].slot = slot;
                return HL_OK;
            }
        } else if (first_tomb == (size_t)-1) {
            first_tomb = pos;
        }
        pos = (pos + 1) & mask;
    }

    size_t target = (first_tomb != (size_t)-1) ? first_tomb : pos;
    if (m->entries[target].state == 2) m->tombstones--;
    char *dup = hl_strdup(key);
    if (!dup) return HL_ERR_NOMEM;
    m->entries[target].key = dup;
    m->entries[target].hash = h;
    m->entries[target].slot = slot;
    m->entries[target].state = 1;
    m->count++;
    return HL_OK;
}

static int id_map_del(hl_id_map_t *m, const char *key, uint32_t *out_slot) {
    if (m->capacity == 0) return 0;
    uint64_t h = hl_hash_bytes(key, strlen(key));
    size_t mask = m->capacity - 1;
    size_t pos = (size_t)(h & mask);
    while (m->entries[pos].state != 0) {
        if (m->entries[pos].state == 1 &&
            m->entries[pos].hash == h &&
            strcmp(m->entries[pos].key, key) == 0) {
            *out_slot = m->entries[pos].slot;
            free(m->entries[pos].key);
            m->entries[pos].key = NULL;
            m->entries[pos].state = 2;
            m->count--;
            m->tombstones++;
            return 1;
        }
        pos = (pos + 1) & mask;
    }
    return 0;
}

/* ---------- Slot Arena ---------- */
static hl_status_t ensure_slot_capacity(hl_db_t *db, size_t needed) {
    if (needed <= db->doc_cap) return HL_OK;
    size_t new_cap = db->doc_cap ? db->doc_cap * 2 : 64;
    while (new_cap < needed) new_cap *= 2;

    hl_doc_slot_t *nd = (hl_doc_slot_t *)realloc(db->docs, new_cap * sizeof(hl_doc_slot_t));
    if (!nd) return HL_ERR_NOMEM;
    memset(nd + db->doc_cap, 0, (new_cap - db->doc_cap) * sizeof(hl_doc_slot_t));
    db->docs = nd;

    if (db->dim > 0) {
        if (db->quantize == HL_QUANT_F32) {
            float *nv = (float *)realloc(db->vecs_f32, new_cap * (size_t)db->dim * sizeof(float));
            if (!nv) return HL_ERR_NOMEM;
            db->vecs_f32 = nv;
        } else {
            int8_t *nv = (int8_t *)realloc(db->vecs_i8, new_cap * (size_t)db->dim * sizeof(int8_t));
            if (!nv) return HL_ERR_NOMEM;
            db->vecs_i8 = nv;
            float *ns = (float *)realloc(db->vecs_i8_scale, new_cap * sizeof(float));
            if (!ns) return HL_ERR_NOMEM;
            db->vecs_i8_scale = ns;
        }
    }

    db->doc_cap = new_cap;
    return HL_OK;
}

static void kill_slot(hl_db_t *db, uint32_t slot) {
    hl_doc_slot_t *doc = &db->docs[slot];
    if (!doc->alive) return;
    hl_bm25_remove_doc(&db->bm25, doc->text, doc->doc_len);
    doc->alive = 0;
    doc->has_vec = 0;
    free(doc->id); doc->id = NULL;
    free(doc->text); doc->text = NULL;
    hl_meta_owned_free(doc->meta, doc->meta_count);
    doc->meta = NULL;
    doc->meta_count = 0;
    if (db->live_count > 0) db->live_count--;
}

/* ---------- Engine Internal Apply (used by live API & WAL replay) ---------- */
hl_status_t hl_engine_apply_upsert(
    hl_db_t *db,
    const char *id,
    const char *text,
    int has_vec,
    const float *unit_vec_f32,
    const int8_t *vec_i8,
    float vec_i8_scale,
    const hl_meta_entry_t *meta,
    size_t meta_count,
    double timestamp,
    uint32_t *out_slot
) {
    hl_status_t st = ensure_slot_capacity(db, db->doc_slots + 1);
    if (st != HL_OK) return st;

    /* Prepare clones before mutating existing state */
    char *id_dup = hl_strdup(id);
    char *text_dup = hl_strdup(text ? text : "");
    hl_meta_owned_t *meta_owned = NULL;
    if (!id_dup || !text_dup) {
        free(id_dup);
        free(text_dup);
        return HL_ERR_NOMEM;
    }
    st = hl_meta_clone_to_owned(meta, meta_count, &meta_owned);
    if (st != HL_OK) {
        free(id_dup);
        free(text_dup);
        return st;
    }

    /* If id already exists, kill old slot */
    uint32_t old_slot = 0;
    if (id_map_get(&db->id_map, id, &old_slot)) {
        kill_slot(db, old_slot);
    }

    uint32_t slot = (uint32_t)db->doc_slots;
    hl_doc_slot_t *doc = &db->docs[slot];
    memset(doc, 0, sizeof(*doc));
    doc->alive = 1;
    doc->has_vec = (uint8_t)(has_vec && db->dim > 0 ? 1 : 0);
    doc->id = id_dup;
    doc->text = text_dup;
    doc->timestamp = timestamp;
    doc->meta = meta_owned;
    doc->meta_count = meta_count;

    if (doc->has_vec) {
        if (db->quantize == HL_QUANT_F32) {
            memcpy(db->vecs_f32 + (size_t)slot * db->dim, unit_vec_f32, (size_t)db->dim * sizeof(float));
        } else if (vec_i8) {
            memcpy(db->vecs_i8 + (size_t)slot * db->dim, vec_i8, db->dim);
            db->vecs_i8_scale[slot] = vec_i8_scale;
        } else {
            hl_vec_quantize_i8(unit_vec_f32, db->vecs_i8 + (size_t)slot * db->dim,
                               &db->vecs_i8_scale[slot], db->dim);
        }
    }

    st = hl_bm25_add_doc(&db->bm25, slot, doc->text, &doc->doc_len);
    if (st != HL_OK) {
        free(doc->id); doc->id = NULL;
        free(doc->text); doc->text = NULL;
        hl_meta_owned_free(doc->meta, doc->meta_count);
        doc->meta = NULL;
        doc->alive = 0;
        return st;
    }

    st = id_map_set(&db->id_map, id, slot);
    if (st != HL_OK) {
        kill_slot(db, slot);
        return st;
    }

    db->doc_slots++;
    db->live_count++;
    if (db->ivf.built && doc->has_vec) {
        st = hl_ivf_add_slot(db, slot);
        if (st != HL_OK) return st;
    }
    if (out_slot) *out_slot = slot;
    return HL_OK;
}

hl_status_t hl_engine_apply_delete(hl_db_t *db, const char *id, int *out_deleted) {
    uint32_t slot = 0;
    if (!id_map_del(&db->id_map, id, &slot)) {
        if (out_deleted) *out_deleted = 0;
        return HL_OK;
    }
    kill_slot(db, slot);
    if (out_deleted) *out_deleted = 1;
    return HL_OK;
}

/* ---------- Public Lifecycle & CRUD ---------- */
hl_status_t hl_open(const char *path, uint32_t dim, hl_quant_t quantize, hl_db_t **out_db) {
    if (!out_db) return HL_ERR_INVALID_ARG;
    if (quantize != HL_QUANT_F32 && quantize != HL_QUANT_INT8) return HL_ERR_INVALID_ARG;
    *out_db = NULL;

    hl_db_t *db = (hl_db_t *)calloc(1, sizeof(hl_db_t));
    if (!db) return HL_ERR_NOMEM;
    db->dim = dim;
    db->quantize = quantize;
    hl_bm25_init(&db->bm25);
    hl_ivf_init(&db->ivf);

    if (path && path[0] != '\0' && strcmp(path, ":memory:") != 0) {
        db->path = hl_strdup(path);
        if (!db->path) {
            hl_close(db);
            return HL_ERR_NOMEM;
        }
        hl_status_t st = hl_storage_open_and_replay(db);
        if (st != HL_OK) {
            hl_close(db);
            return st;
        }
    }

    *out_db = db;
    return HL_OK;
}

void hl_close(hl_db_t *db) {
    if (!db) return;
    if (db->fp) fclose(db->fp);
    for (size_t i = 0; i < db->doc_slots; i++) {
        if (db->docs[i].alive) {
            free(db->docs[i].id);
            free(db->docs[i].text);
            hl_meta_owned_free(db->docs[i].meta, db->docs[i].meta_count);
        }
    }
    free(db->docs);
    free(db->vecs_f32);
    free(db->vecs_i8);
    free(db->vecs_i8_scale);
    id_map_free(&db->id_map);
    hl_bm25_free(&db->bm25);
    hl_ivf_free(&db->ivf);
    free(db->path);
    free(db);
}

hl_status_t hl_upsert(
    hl_db_t *db,
    const char *id,
    const char *text,
    const float *vector,
    const hl_meta_entry_t *meta,
    size_t meta_count,
    double timestamp
) {
    if (!db || !id || id[0] == '\0') return HL_ERR_INVALID_ARG;

    if (timestamp <= 0.0) {
        timestamp = (double)time(NULL);
    }

    float *unit_vec = NULL;
    int has_vec = 0;
    if (vector) {
        if (db->dim == 0) return HL_ERR_DIM_MISMATCH;
        unit_vec = (float *)malloc((size_t)db->dim * sizeof(float));
        if (!unit_vec) return HL_ERR_NOMEM;
        hl_vec_normalize(vector, unit_vec, db->dim);
        has_vec = 1;
    }

    uint32_t slot = 0;
    hl_status_t st = hl_engine_apply_upsert(
        db, id, text ? text : "", has_vec, unit_vec, NULL, 0.0f,
        meta, meta_count, timestamp, &slot
    );
    free(unit_vec);
    if (st != HL_OK) return st;

    return hl_storage_append_upsert(db, slot);
}

hl_status_t hl_get(hl_db_t *db, const char *id, hl_doc_view_t *out_doc) {
    if (!db || !id || !out_doc) return HL_ERR_INVALID_ARG;
    memset(out_doc, 0, sizeof(*out_doc));

    uint32_t slot = 0;
    if (!id_map_get(&db->id_map, id, &slot)) return HL_ERR_NOT_FOUND;
    const hl_doc_slot_t *doc = &db->docs[slot];
    if (!doc->alive) return HL_ERR_NOT_FOUND;

    out_doc->id = hl_strdup(doc->id);
    out_doc->text = hl_strdup(doc->text);
    out_doc->timestamp = doc->timestamp;
    out_doc->has_vector = doc->has_vec;
    out_doc->dim = db->dim;
    if (!out_doc->id || !out_doc->text) {
        hl_free_doc(out_doc);
        return HL_ERR_NOMEM;
    }

    if (doc->has_vec && db->dim > 0) {
        out_doc->vector = (float *)malloc((size_t)db->dim * sizeof(float));
        if (!out_doc->vector) {
            hl_free_doc(out_doc);
            return HL_ERR_NOMEM;
        }
        if (db->quantize == HL_QUANT_F32) {
            memcpy(out_doc->vector, db->vecs_f32 + (size_t)slot * db->dim, (size_t)db->dim * sizeof(float));
        } else {
            hl_vec_dequantize_i8(db->vecs_i8 + (size_t)slot * db->dim,
                                 db->vecs_i8_scale[slot], out_doc->vector, db->dim);
        }
    }

    hl_status_t st = hl_meta_clone_to_public(doc->meta, doc->meta_count, &out_doc->meta);
    if (st != HL_OK) {
        hl_free_doc(out_doc);
        return st;
    }
    out_doc->meta_count = doc->meta_count;
    return HL_OK;
}

void hl_free_doc(hl_doc_view_t *doc) {
    if (!doc) return;
    free(doc->id);
    free(doc->text);
    free(doc->vector);
    hl_meta_public_free(doc->meta, doc->meta_count);
    memset(doc, 0, sizeof(*doc));
}

hl_status_t hl_delete(hl_db_t *db, const char *id, int *out_deleted) {
    if (!db || !id || id[0] == '\0') return HL_ERR_INVALID_ARG;
    int deleted = 0;
    hl_status_t st = hl_engine_apply_delete(db, id, &deleted);
    if (out_deleted) *out_deleted = deleted;
    if (st != HL_OK) return st;
    if (deleted) {
        return hl_storage_append_delete(db, id);
    }
    return HL_OK;
}

hl_status_t hl_begin_batch(hl_db_t *db) {
    if (!db) return HL_ERR_INVALID_ARG;
    db->in_batch++;
    return HL_OK;
}

hl_status_t hl_end_batch(hl_db_t *db) {
    if (!db) return HL_ERR_INVALID_ARG;
    if (db->in_batch > 0) db->in_batch--;
    if (db->in_batch == 0) {
        return hl_storage_flush(db);
    }
    return HL_OK;
}

hl_status_t hl_list_ids(
    hl_db_t *db,
    const hl_filter_cond_t *filters,
    size_t filter_count,
    size_t offset,
    size_t limit,
    char ***out_ids,
    size_t *out_count
) {
    if (!db || !out_ids || !out_count) return HL_ERR_INVALID_ARG;
    *out_ids = NULL;
    *out_count = 0;
    if (db->live_count == 0) return HL_OK;

    size_t cap = (limit > 0 && limit < db->live_count) ? limit : db->live_count;
    char **ids = (char **)malloc(cap * sizeof(char *));
    if (!ids) return HL_ERR_NOMEM;

    size_t matched = 0;
    size_t count = 0;
    for (size_t s = 0; s < db->doc_slots; s++) {
        if (!db->docs[s].alive) continue;
        if (filter_count > 0 && !hl_doc_matches_filters(&db->docs[s], filters, filter_count)) {
            continue;
        }
        if (matched < offset) {
            matched++;
            continue;
        }
        matched++;
        if (count == cap) {
            size_t nc = cap * 2;
            char **nids = (char **)realloc(ids, nc * sizeof(char *));
            if (!nids) {
                hl_free_ids(ids, count);
                return HL_ERR_NOMEM;
            }
            ids = nids;
            cap = nc;
        }
        ids[count] = hl_strdup(db->docs[s].id);
        if (!ids[count]) {
            hl_free_ids(ids, count);
            return HL_ERR_NOMEM;
        }
        count++;
        if (limit > 0 && count >= limit) break;
    }

    if (count == 0) {
        free(ids);
        ids = NULL;
    }
    *out_ids = ids;
    *out_count = count;
    return HL_OK;
}

void hl_free_ids(char **ids, size_t count) {
    if (!ids) return;
    for (size_t i = 0; i < count; i++) free(ids[i]);
    free(ids);
}

/* ---------- Hybrid Search ---------- */
typedef struct {
    uint32_t slot;
    double score;
    double ts;
} hl_rank_item_t;

static int cmp_rank_desc(const void *a, const void *b) {
    const hl_rank_item_t *ra = (const hl_rank_item_t *)a;
    const hl_rank_item_t *rb = (const hl_rank_item_t *)b;
    if (rb->score > ra->score) return 1;
    if (rb->score < ra->score) return -1;
    if (rb->ts > ra->ts) return 1;
    if (rb->ts < ra->ts) return -1;
    return (ra->slot < rb->slot) ? -1 : (ra->slot > rb->slot ? 1 : 0);
}

hl_status_t hl_search(
    hl_db_t *db,
    const hl_search_params_t *params,
    hl_search_hit_t **out_hits,
    size_t *out_count
) {
    if (!db || !params || !out_hits || !out_count) return HL_ERR_INVALID_ARG;
    *out_hits = NULL;
    *out_count = 0;

    if (db->live_count == 0) return HL_OK;

    int use_bm25 = (params->query_text && params->query_text[0] != '\0');
    int use_vec = (params->query_vector != NULL);
    if (use_vec && db->dim == 0) return HL_ERR_DIM_MISMATCH;

    size_t top_k = params->top_k > 0 ? params->top_k : 10;
    double alpha = params->alpha;
    if (alpha < 0.0) alpha = 0.0;
    if (alpha > 1.0) alpha = 1.0;
    double rrf_k = params->rrf_k > 0.0 ? params->rrf_k : 60.0;
    double now_ts = params->now_ts > 0.0 ? params->now_ts : (double)time(NULL);

    size_t nslots = db->doc_slots;
    uint8_t *pass_mask = NULL;
    size_t pass_count = db->live_count;
    if (params->filter_count > 0) {
        pass_mask = (uint8_t *)calloc(nslots, 1);
        if (!pass_mask) return HL_ERR_NOMEM;
        pass_count = 0;
        for (size_t s = 0; s < nslots; s++) {
            if (db->docs[s].alive &&
                hl_doc_matches_filters(&db->docs[s], params->filters, params->filter_count)) {
                pass_mask[s] = 1;
                pass_count++;
            }
        }
    }

    double *bm25_scores = (double *)calloc(nslots, sizeof(double));
    double *vec_scores = (double *)calloc(nslots, sizeof(double));
    uint8_t *has_vec_score = (uint8_t *)calloc(nslots, 1);
    if (!bm25_scores || !vec_scores || !has_vec_score) {
        free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
        return HL_ERR_NOMEM;
    }

    hl_status_t st = HL_OK;
    if (use_bm25) {
        st = hl_bm25_score(db, params->query_text, pass_mask, bm25_scores);
        if (st != HL_OK) {
            free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
            return st;
        }
    }

    if (use_vec) {
        float *q_unit = (float *)malloc((size_t)db->dim * sizeof(float));
        if (!q_unit) {
            free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
            return HL_ERR_NOMEM;
        }
        hl_vec_normalize(params->query_vector, q_unit, db->dim);

        /* Use IVF when built and candidate set isn't tiny after pre-filtering */
        int use_ivf = db->ivf.built && !(pass_mask && pass_count <= top_k * 8);
        if (use_ivf) {
            st = hl_ivf_score(db, q_unit, pass_mask, params->nprobe, vec_scores, has_vec_score);
            if (st != HL_OK) {
                free(q_unit);
                free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
                return st;
            }
        } else {
            for (size_t s = 0; s < nslots; s++) {
                if (!db->docs[s].alive || !db->docs[s].has_vec) continue;
                if (pass_mask && !pass_mask[s]) continue;
                float sim = (db->quantize == HL_QUANT_F32)
                    ? hl_dot_f32(q_unit, db->vecs_f32 + s * (size_t)db->dim, db->dim)
                    : hl_dot_f32_i8(q_unit, db->vecs_i8 + s * (size_t)db->dim,
                                    db->vecs_i8_scale[s], db->dim);
                vec_scores[s] = (double)sim;
                has_vec_score[s] = 1;
            }
        }
        free(q_unit);
    }

    /* Fuse scores */
    double *final_scores = (double *)calloc(nslots, sizeof(double));
    uint8_t *eligible = (uint8_t *)calloc(nslots, 1);
    if (!final_scores || !eligible) {
        free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
        free(final_scores); free(eligible);
        return HL_ERR_NOMEM;
    }

    if (use_bm25 && use_vec) {
        if (params->fusion == HL_FUSION_RRF) {
            hl_rank_item_t *b_list = (hl_rank_item_t *)malloc(nslots * sizeof(hl_rank_item_t));
            hl_rank_item_t *v_list = (hl_rank_item_t *)malloc(nslots * sizeof(hl_rank_item_t));
            if (!b_list || !v_list) {
                free(b_list); free(v_list);
                free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
                free(final_scores); free(eligible);
                return HL_ERR_NOMEM;
            }
            size_t b_n = 0, v_n = 0;
            for (size_t s = 0; s < nslots; s++) {
                if (!db->docs[s].alive) continue;
                if (pass_mask && !pass_mask[s]) continue;
                if (bm25_scores[s] > 0.0) {
                    b_list[b_n].slot = (uint32_t)s;
                    b_list[b_n].score = bm25_scores[s];
                    b_list[b_n].ts = db->docs[s].timestamp;
                    b_n++;
                }
                if (has_vec_score[s]) {
                    v_list[v_n].slot = (uint32_t)s;
                    v_list[v_n].score = vec_scores[s];
                    v_list[v_n].ts = db->docs[s].timestamp;
                    v_n++;
                }
            }
            if (b_n > 1) qsort(b_list, b_n, sizeof(hl_rank_item_t), cmp_rank_desc);
            if (v_n > 1) qsort(v_list, v_n, sizeof(hl_rank_item_t), cmp_rank_desc);

            for (size_t r = 0; r < b_n; r++) {
                uint32_t s = b_list[r].slot;
                final_scores[s] += (1.0 - alpha) / (rrf_k + (double)(r + 1));
                eligible[s] = 1;
            }
            for (size_t r = 0; r < v_n; r++) {
                uint32_t s = v_list[r].slot;
                final_scores[s] += alpha / (rrf_k + (double)(r + 1));
                eligible[s] = 1;
            }
            free(b_list);
            free(v_list);
        } else {
            /* Weighted min-max BM25 + clamped cosine */
            double max_bm25 = 0.0;
            for (size_t s = 0; s < nslots; s++) {
                if (bm25_scores[s] > max_bm25) max_bm25 = bm25_scores[s];
            }
            for (size_t s = 0; s < nslots; s++) {
                if (!db->docs[s].alive) continue;
                if (pass_mask && !pass_mask[s]) continue;
                if (bm25_scores[s] <= 0.0 && !has_vec_score[s]) continue;
                double bn = max_bm25 > 0.0 ? (bm25_scores[s] / max_bm25) : 0.0;
                double vn = has_vec_score[s] ? (vec_scores[s] > 0.0 ? vec_scores[s] : 0.0) : 0.0;
                final_scores[s] = (1.0 - alpha) * bn + alpha * vn;
                eligible[s] = 1;
            }
        }
    } else if (use_bm25) {
        for (size_t s = 0; s < nslots; s++) {
            if (bm25_scores[s] > 0.0) {
                final_scores[s] = bm25_scores[s];
                eligible[s] = 1;
            }
        }
    } else if (use_vec) {
        for (size_t s = 0; s < nslots; s++) {
            if (has_vec_score[s]) {
                final_scores[s] = vec_scores[s];
                eligible[s] = 1;
            }
        }
    } else {
        /* Metadata-only query */
        for (size_t s = 0; s < nslots; s++) {
            if (!db->docs[s].alive) continue;
            if (pass_mask && !pass_mask[s]) continue;
            final_scores[s] = 1.0;
            eligible[s] = 1;
        }
    }

    /* Apply exponential recency decay if requested */
    if (params->half_life_days > 0.0) {
        const double ln2 = 0.6931471805599453;
        for (size_t s = 0; s < nslots; s++) {
            if (!eligible[s]) continue;
            double age_days = (now_ts - db->docs[s].timestamp) / 86400.0;
            if (age_days < 0.0) age_days = 0.0;
            double decay = exp(-ln2 * age_days / params->half_life_days);
            final_scores[s] *= decay;
        }
    }

    /* Collect & sort candidates */
    hl_rank_item_t *cands = (hl_rank_item_t *)malloc(nslots * sizeof(hl_rank_item_t));
    if (!cands) {
        free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
        free(final_scores); free(eligible);
        return HL_ERR_NOMEM;
    }
    size_t cand_n = 0;
    for (size_t s = 0; s < nslots; s++) {
        if (!eligible[s]) continue;
        cands[cand_n].slot = (uint32_t)s;
        cands[cand_n].score = final_scores[s];
        cands[cand_n].ts = db->docs[s].timestamp;
        cand_n++;
    }
    if (cand_n > 1) {
        qsort(cands, cand_n, sizeof(hl_rank_item_t), cmp_rank_desc);
    }

    size_t ret_n = cand_n < top_k ? cand_n : top_k;
    hl_search_hit_t *hits = NULL;
    if (ret_n > 0) {
        hits = (hl_search_hit_t *)calloc(ret_n, sizeof(hl_search_hit_t));
        if (!hits) {
            free(cands);
            free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
            free(final_scores); free(eligible);
            return HL_ERR_NOMEM;
        }
        for (size_t i = 0; i < ret_n; i++) {
            uint32_t s = cands[i].slot;
            const hl_doc_slot_t *doc = &db->docs[s];
            hits[i].id = hl_strdup(doc->id);
            hits[i].text = hl_strdup(doc->text);
            hits[i].score = final_scores[s];
            hits[i].bm25_score = bm25_scores[s];
            hits[i].vector_score = has_vec_score[s] ? vec_scores[s] : 0.0;
            hits[i].timestamp = doc->timestamp;
            if (!hits[i].id || !hits[i].text ||
                hl_meta_clone_to_public(doc->meta, doc->meta_count, &hits[i].meta) != HL_OK) {
                hl_free_hits(hits, ret_n);
                free(cands);
                free(pass_mask); free(bm25_scores); free(vec_scores); free(has_vec_score);
                free(final_scores); free(eligible);
                return HL_ERR_NOMEM;
            }
            hits[i].meta_count = doc->meta_count;
        }
    }

    free(cands);
    free(pass_mask);
    free(bm25_scores);
    free(vec_scores);
    free(has_vec_score);
    free(final_scores);
    free(eligible);

    *out_hits = hits;
    *out_count = ret_n;
    return HL_OK;
}

void hl_free_hits(hl_search_hit_t *hits, size_t count) {
    if (!hits) return;
    for (size_t i = 0; i < count; i++) {
        free(hits[i].id);
        free(hits[i].text);
        hl_meta_public_free(hits[i].meta, hits[i].meta_count);
    }
    free(hits);
}

/* ---------- IVF Approximate Index ---------- */
hl_status_t hl_build_index(hl_db_t *db, uint32_t nlist, uint32_t nprobe, uint32_t max_iters) {
    hl_status_t st = hl_ivf_build(db, nlist, nprobe, max_iters);
    if (st != HL_OK) return st;
    if (db->ivf.built) {
        return hl_storage_append_ivf(db);
    }
    return HL_OK;
}

void hl_drop_index(hl_db_t *db) {
    if (!db) return;
    int was_built = db->ivf.built;
    hl_ivf_free(&db->ivf);
    if (was_built) {
        (void)hl_storage_append_ivf_drop(db);
    }
}

/* ---------- Compaction & Introspection ---------- */
hl_status_t hl_compact(hl_db_t *db) {
    if (!db) return HL_ERR_INVALID_ARG;

    int had_ivf = db->ivf.built;
    uint32_t old_nlist = db->ivf.nlist;
    uint32_t old_nprobe = db->ivf.default_nprobe;
    float *saved_centroids = NULL;
    if (had_ivf && db->dim > 0) {
        size_t bytes = (size_t)old_nlist * db->dim * sizeof(float);
        saved_centroids = (float *)malloc(bytes);
        if (!saved_centroids) return HL_ERR_NOMEM;
        memcpy(saved_centroids, db->ivf.centroids, bytes);
    }

    /* 1. Compact on-disk WAL first (includes persisted IVF record if built) */
    hl_status_t st = hl_storage_compact(db);
    if (st != HL_OK) {
        free(saved_centroids);
        return st;
    }

    /* 2. Rebuild in-memory arena & BM25 index tightly to reclaim dead slots */
    size_t live = db->live_count;
    size_t new_cap = live > 64 ? live : 64;

    hl_doc_slot_t *new_docs = (hl_doc_slot_t *)calloc(new_cap, sizeof(hl_doc_slot_t));
    float *new_f32 = NULL;
    int8_t *new_i8 = NULL;
    float *new_scale = NULL;
    if (!new_docs) { free(saved_centroids); return HL_ERR_NOMEM; }

    if (db->dim > 0) {
        if (db->quantize == HL_QUANT_F32) {
            new_f32 = (float *)malloc(new_cap * (size_t)db->dim * sizeof(float));
            if (!new_f32) { free(saved_centroids); free(new_docs); return HL_ERR_NOMEM; }
        } else {
            new_i8 = (int8_t *)malloc(new_cap * (size_t)db->dim * sizeof(int8_t));
            new_scale = (float *)malloc(new_cap * sizeof(float));
            if (!new_i8 || !new_scale) {
                free(saved_centroids); free(new_docs); free(new_i8); free(new_scale);
                return HL_ERR_NOMEM;
            }
        }
    }

    hl_id_map_t new_map = {0};
    hl_bm25_index_t new_bm25;
    hl_bm25_init(&new_bm25);

    uint32_t dst = 0;
    for (size_t s = 0; s < db->doc_slots; s++) {
        if (!db->docs[s].alive) continue;
        new_docs[dst] = db->docs[s];
        if (db->docs[s].has_vec && db->dim > 0) {
            if (db->quantize == HL_QUANT_F32) {
                memcpy(new_f32 + (size_t)dst * db->dim, db->vecs_f32 + s * (size_t)db->dim,
                       (size_t)db->dim * sizeof(float));
            } else {
                memcpy(new_i8 + (size_t)dst * db->dim, db->vecs_i8 + s * (size_t)db->dim, db->dim);
                new_scale[dst] = db->vecs_i8_scale[s];
            }
        }
        st = hl_bm25_add_doc(&new_bm25, dst, new_docs[dst].text, &new_docs[dst].doc_len);
        if (st != HL_OK) break;
        st = id_map_set(&new_map, new_docs[dst].id, dst);
        if (st != HL_OK) break;
        dst++;
    }

    if (st != HL_OK) {
        free(saved_centroids);
        free(new_docs); free(new_f32); free(new_i8); free(new_scale);
        id_map_free(&new_map);
        hl_bm25_free(&new_bm25);
        return st;
    }

    free(db->docs);
    free(db->vecs_f32);
    free(db->vecs_i8);
    free(db->vecs_i8_scale);
    id_map_free(&db->id_map);
    hl_bm25_free(&db->bm25);

    db->docs = new_docs;
    db->doc_slots = dst;
    db->doc_cap = new_cap;
    db->vecs_f32 = new_f32;
    db->vecs_i8 = new_i8;
    db->vecs_i8_scale = new_scale;
    db->id_map = new_map;
    db->bm25 = new_bm25;

    hl_ivf_free(&db->ivf);
    if (had_ivf && saved_centroids && db->dim > 0) {
        st = hl_ivf_restore(db, old_nlist, old_nprobe, saved_centroids);
        free(saved_centroids);
        if (st != HL_OK) return st;
    } else {
        free(saved_centroids);
    }
    return HL_OK;
}

hl_status_t hl_stats(hl_db_t *db, hl_stats_t *out_stats) {
    if (!db || !out_stats) return HL_ERR_INVALID_ARG;
    out_stats->doc_count = db->live_count;
    out_stats->total_slots = db->doc_slots;
    out_stats->dead_slots = db->doc_slots - db->live_count;
    out_stats->unique_terms = db->bm25.unique_terms;
    out_stats->dim = db->dim;
    out_stats->quantize = db->quantize;
    out_stats->file_size_bytes = hl_storage_file_size(db);
    out_stats->ivf_built = db->ivf.built;
    out_stats->ivf_nlist = db->ivf.nlist;
    out_stats->ivf_nprobe = db->ivf.default_nprobe;
    return HL_OK;
}

size_t hl_count(const hl_db_t *db) {
    return db ? db->live_count : 0;
}

const char *hl_strerror(hl_status_t status) {
    switch (status) {
        case HL_OK:               return "ok";
        case HL_ERR_INVALID_ARG:  return "invalid argument";
        case HL_ERR_NOMEM:        return "out of memory";
        case HL_ERR_IO:           return "I/O error";
        case HL_ERR_CORRUPT:      return "corrupt database file";
        case HL_ERR_DIM_MISMATCH: return "vector dimension mismatch";
        case HL_ERR_NOT_FOUND:    return "document not found";
        default:                  return "unknown error";
    }
}

#ifdef __cplusplus
}
#endif

#endif /* HYBRILITE_IMPLEMENTATION_DONE */
#endif /* HYBRILITE_IMPLEMENTATION */
