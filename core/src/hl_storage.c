#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif

#include "hl_internal.h"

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
