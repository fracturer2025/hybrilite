#ifndef HL_INTERNAL_H
#define HL_INTERNAL_H

#include "hybrilite.h"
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
