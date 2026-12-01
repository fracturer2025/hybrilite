#include "hl_internal.h"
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
