#include "hl_internal.h"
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
