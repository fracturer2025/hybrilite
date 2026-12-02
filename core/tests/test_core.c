#include "hybrilite.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_basic_crud_and_persistence(void) {
    const char *path = "test_core_basic.hdb";
    remove(path);

    hl_db_t *db = NULL;
    assert(hl_open(path, 4, HL_QUANT_INT8, &db) == HL_OK);
    assert(hl_count(db) == 0);

    float v1[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v2[4] = {0.0f, 1.0f, 0.0f, 0.0f};
    float v3[4] = {0.7f, 0.7f, 0.0f, 0.0f};

    hl_meta_entry_t m1[2];
    m1[0].key = "topic"; m1[0].type = HL_META_STR; m1[0].val.str_val = "systems";
    m1[1].key = "priority"; m1[1].type = HL_META_INT; m1[1].val.int_val = 5;

    hl_meta_entry_t m2[2];
    m2[0].key = "topic"; m2[0].type = HL_META_STR; m2[0].val.str_val = "ai";
    m2[1].key = "priority"; m2[1].type = HL_META_INT; m2[1].val.int_val = 2;

    assert(hl_upsert(db, "doc1", "C99 hybrid search engine getUserId_v2", v1, m1, 2, 1700000000.0) == HL_OK);
    assert(hl_upsert(db, "doc2", "本地 AI Agent 记忆与混合检索引擎", v2, m2, 2, 1700086400.0) == HL_OK);
    assert(hl_upsert(db, "doc3", "Python binding with Stable ABI", v3, m1, 2, 1700172800.0) == HL_OK);
    assert(hl_count(db) == 3);

    /* Get */
    hl_doc_view_t view;
    assert(hl_get(db, "doc2", &view) == HL_OK);
    assert(strcmp(view.id, "doc2") == 0);
    assert(view.has_vector == 1);
    assert(view.meta_count == 2);
    hl_free_doc(&view);

    /* Close and reopen to test WAL replay */
    hl_close(db);
    db = NULL;

    assert(hl_open(path, 0, HL_QUANT_F32, &db) == HL_OK);
    assert(hl_count(db) == 3);

    hl_stats_t st;
    assert(hl_stats(db, &st) == HL_OK);
    assert(st.dim == 4);
    assert(st.quantize == HL_QUANT_INT8);
    assert(st.doc_count == 3);

    /* Chinese BM25 query */
    hl_search_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.query_text = "混合检索";
    sp.top_k = 5;
    hl_search_hit_t *hits = NULL;
    size_t nhits = 0;
    assert(hl_search(db, &sp, &hits, &nhits) == HL_OK);
    assert(nhits == 1);
    assert(strcmp(hits[0].id, "doc2") == 0);
    hl_free_hits(hits, nhits);

    /* camelCase + snake_case code query */
    memset(&sp, 0, sizeof(sp));
    sp.query_text = "user id";
    sp.top_k = 5;
    assert(hl_search(db, &sp, &hits, &nhits) == HL_OK);
    assert(nhits == 1);
    assert(strcmp(hits[0].id, "doc1") == 0);
    hl_free_hits(hits, nhits);

    /* Pre-filtered vector + BM25 hybrid search */
    hl_filter_cond_t f;
    memset(&f, 0, sizeof(f));
    f.key = "priority";
    f.op = HL_OP_GTE;
    f.type = HL_META_INT;
    f.val.int_val = 5;

    memset(&sp, 0, sizeof(sp));
    sp.query_text = "engine";
    sp.query_vector = v1;
    sp.filters = &f;
    sp.filter_count = 1;
    sp.fusion = HL_FUSION_RRF;
    sp.alpha = 0.5;
    sp.top_k = 5;
    assert(hl_search(db, &sp, &hits, &nhits) == HL_OK);
    assert(nhits == 2); /* doc1 & doc3 pass priority >= 5; doc2 filtered out */
    assert(strcmp(hits[0].id, "doc1") == 0);
    hl_free_hits(hits, nhits);

    /* Delete & compact */
    int deleted = 0;
    assert(hl_delete(db, "doc3", &deleted) == HL_OK);
    assert(deleted == 1);
    assert(hl_count(db) == 2);
    assert(hl_compact(db) == HL_OK);

    assert(hl_stats(db, &st) == HL_OK);
    assert(st.doc_count == 2);
    assert(st.dead_slots == 0);

    hl_close(db);
    remove(path);
    printf("[PASS] test_basic_crud_and_persistence\n");
}

static void test_time_decay(void) {
    hl_db_t *db = NULL;
    assert(hl_open(":memory:", 2, HL_QUANT_F32, &db) == HL_OK);

    float v[2] = {1.0f, 0.0f};
    double t_old = 1700000000.0;
    double t_new = t_old + 14.0 * 86400.0; /* 14 days newer */

    assert(hl_upsert(db, "old", "agent memory search", v, NULL, 0, t_old) == HL_OK);
    assert(hl_upsert(db, "new", "agent memory search", v, NULL, 0, t_new) == HL_OK);

    hl_search_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.query_text = "agent memory";
    sp.query_vector = v;
    sp.alpha = 0.5;
    sp.half_life_days = 7.0;
    sp.now_ts = t_new;
    sp.top_k = 2;

    hl_search_hit_t *hits = NULL;
    size_t nhits = 0;
    assert(hl_search(db, &sp, &hits, &nhits) == HL_OK);
    assert(nhits == 2);
    assert(strcmp(hits[0].id, "new") == 0);
    assert(strcmp(hits[1].id, "old") == 0);
    /* 14 days with 7-day half-life => ~0.25x ratio */
    double ratio = hits[1].score / hits[0].score;
    assert(fabs(ratio - 0.25) < 0.05);
    hl_free_hits(hits, nhits);

    hl_close(db);
    printf("[PASS] test_time_decay\n");
}

static void test_ivf_index_and_incremental_insert(void) {
    hl_db_t *db = NULL;
    assert(hl_open(":memory:", 16, HL_QUANT_INT8, &db) == HL_OK);

    /* Insert 200 clustered vectors */
    for (int i = 0; i < 200; i++) {
        float v[16];
        int cluster = i % 8;
        for (int d = 0; d < 16; d++) {
            v[d] = (d / 2 == cluster) ? 1.0f : (0.05f * (float)((i + d) % 5));
        }
        char id[32];
        snprintf(id, sizeof(id), "vec_%d", i);
        assert(hl_upsert(db, id, "clustered document", v, NULL, 0, 1700000000.0 + i) == HL_OK);
    }

    assert(hl_build_index(db, 8, 2, 10) == HL_OK);
    hl_stats_t st;
    assert(hl_stats(db, &st) == HL_OK);
    assert(st.ivf_built == 1);
    assert(st.ivf_nlist == 8);
    assert(st.ivf_nprobe == 2);

    /* Incremental insert AFTER building IVF must also be indexed */
    float target[16] = {0};
    target[0] = 1.0f;
    target[1] = 1.0f;
    assert(hl_upsert(db, "vec_exact", "exact target", target, NULL, 0, 1700009999.0) == HL_OK);

    hl_search_params_t sp;
    memset(&sp, 0, sizeof(sp));
    sp.query_vector = target;
    sp.top_k = 5;
    sp.nprobe = 3;

    hl_search_hit_t *hits = NULL;
    size_t nhits = 0;
    assert(hl_search(db, &sp, &hits, &nhits) == HL_OK);
    assert(nhits == 5);
    assert(strcmp(hits[0].id, "vec_exact") == 0);
    hl_free_hits(hits, nhits);

    hl_drop_index(db);
    assert(hl_stats(db, &st) == HL_OK);
    assert(st.ivf_built == 0);

    hl_close(db);
    printf("[PASS] test_ivf_index_and_incremental_insert\n");
}

static void test_v03_persisted_ivf_filters_batch_and_list(void) {
    const char *path = "test_core_v03.hdb";
    remove(path);

    hl_db_t *db = NULL;
    assert(hl_open(path, 8, HL_QUANT_INT8, &db) == HL_OK);
    assert(hl_begin_batch(db) == HL_OK);

    for (int i = 0; i < 64; i++) {
        float v[8];
        int c = i % 4;
        for (int d = 0; d < 8; d++) v[d] = (d / 2 == c) ? 1.0f : 0.05f;
        char id[32], pbuf[64];
        snprintf(id, sizeof(id), "item_%02d", i);
        snprintf(pbuf, sizeof(pbuf), "%s/file_%d.c", (i % 2 == 0) ? "src/core" : "tests/unit", i);

        hl_meta_entry_t m[2];
        m[0].key = "path"; m[0].type = HL_META_STR; m[0].val.str_val = pbuf;
        m[1].key = "note"; m[1].type = HL_META_STR; m[1].val.str_val = (i % 4 == 0) ? "URGENT fix" : "normal";
        assert(hl_upsert(db, id, "batch document", v, m, (i % 8 == 0) ? 1 : 2, 1700000000.0 + i) == HL_OK);
    }
    assert(hl_end_batch(db) == HL_OK);

    assert(hl_build_index(db, 4, 2, 10) == HL_OK);
    hl_close(db);
    db = NULL;

    /* Reopen: IVF index must be restored from .hdb without calling build_index! */
    assert(hl_open(path, 0, HL_QUANT_F32, &db) == HL_OK);
    hl_stats_t st;
    assert(hl_stats(db, &st) == HL_OK);
    assert(st.doc_count == 64);
    assert(st.ivf_built == 1);
    assert(st.ivf_nlist == 4);
    assert(st.ivf_nprobe == 2);

    /* Test $prefix + $contains + $exists via hl_list_ids */
    hl_filter_cond_t flt[2];
    memset(flt, 0, sizeof(flt));
    flt[0].key = "path"; flt[0].op = HL_OP_PREFIX; flt[0].type = HL_META_STR; flt[0].val.str_val = "src/core/";
    flt[1].key = "note"; flt[1].op = HL_OP_CONTAINS; flt[1].type = HL_META_STR; flt[1].val.str_val = "urgent";

    char **ids = NULL;
    size_t nids = 0;
    assert(hl_list_ids(db, flt, 2, 0, 100, &ids, &nids) == HL_OK);
    assert(nids == 8); /* i % 4 == 0 && i % 8 != 0 => 8 docs */
    hl_free_ids(ids, nids);

    hl_filter_cond_t ex;
    memset(&ex, 0, sizeof(ex));
    ex.key = "note"; ex.op = HL_OP_EXISTS; ex.type = HL_META_BOOL; ex.val.bool_val = 0;
    assert(hl_list_ids(db, &ex, 1, 0, 100, &ids, &nids) == HL_OK);
    assert(nids == 8); /* i % 8 == 0 => 8 docs without "note" */
    hl_free_ids(ids, nids);

    hl_close(db);
    remove(path);
    printf("[PASS] test_v03_persisted_ivf_filters_batch_and_list\n");
}

int main(void) {
    test_basic_crud_and_persistence();
    test_time_decay();
    test_ivf_index_and_incremental_insert();
    test_v03_persisted_ivf_filters_batch_and_list();
    printf("All C99 core tests passed!\n");
    return 0;
}
