#include "hl_internal.h"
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
