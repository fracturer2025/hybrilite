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
