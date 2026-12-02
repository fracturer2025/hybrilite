#include "hl_internal.h"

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
