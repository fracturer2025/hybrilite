#define PY_SSIZE_T_CLEAN
#define Py_LIMITED_API 0x03090000
#include <Python.h>

#include "hybrilite.h"
#include <stdlib.h>
#include <string.h>

typedef struct {
    PyObject_HEAD
    hl_db_t *db;
} PyHybridDB;

/* ---------- Helpers (100% Python 3.9 Stable ABI compliant) ---------- */

static void set_hl_error(hl_status_t st) {
    const char *msg = hl_strerror(st);
    switch (st) {
        case HL_ERR_INVALID_ARG:
        case HL_ERR_DIM_MISMATCH:
            PyErr_SetString(PyExc_ValueError, msg);
            break;
        case HL_ERR_NOMEM:
            PyErr_NoMemory();
            break;
        case HL_ERR_IO:
            PyErr_SetString(PyExc_OSError, msg);
            break;
        case HL_ERR_CORRUPT:
            PyErr_SetString(PyExc_RuntimeError, msg);
            break;
        case HL_ERR_NOT_FOUND:
            PyErr_SetString(PyExc_KeyError, msg);
            break;
        default:
            PyErr_SetString(PyExc_RuntimeError, msg);
            break;
    }
}

/* Convert a Python str to a newly malloc'd UTF-8 C string. */
static char *py_str_to_c(PyObject *obj) {
    if (!PyUnicode_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "expected str");
        return NULL;
    }
    PyObject *utf8 = PyUnicode_AsUTF8String(obj);
    if (!utf8) return NULL;
    char *buf = NULL;
    Py_ssize_t len = 0;
    if (PyBytes_AsStringAndSize(utf8, &buf, &len) < 0) {
        Py_DECREF(utf8);
        return NULL;
    }
    char *copy = (char *)malloc((size_t)len + 1);
    if (!copy) {
        Py_DECREF(utf8);
        PyErr_NoMemory();
        return NULL;
    }
    if (len > 0) memcpy(copy, buf, (size_t)len);
    copy[len] = '\0';
    Py_DECREF(utf8);
    return copy;
}

/* Parse a vector (list/tuple/sequence of floats, or packed float32 bytes). */
static int py_parse_vector(PyObject *obj, uint32_t expected_dim, float **out_vec) {
    *out_vec = NULL;
    if (!obj || obj == Py_None) return 0;

    if (expected_dim == 0) {
        PyErr_SetString(PyExc_ValueError, "vector provided for database with dim=0");
        return -1;
    }

    if (PyBytes_Check(obj)) {
        char *buf = NULL;
        Py_ssize_t len = 0;
        if (PyBytes_AsStringAndSize(obj, &buf, &len) < 0) return -1;
        if ((size_t)len != (size_t)expected_dim * sizeof(float)) {
            PyErr_Format(PyExc_ValueError, "vector byte length mismatch: expected %u bytes, got %zd",
                         expected_dim * (uint32_t)sizeof(float), len);
            return -1;
        }
        float *v = (float *)malloc((size_t)expected_dim * sizeof(float));
        if (!v) { PyErr_NoMemory(); return -1; }
        memcpy(v, buf, (size_t)len);
        *out_vec = v;
        return 0;
    }

    if (!PySequence_Check(obj)) {
        PyErr_SetString(PyExc_TypeError, "vector must be a sequence of floats or float32 bytes");
        return -1;
    }

    Py_ssize_t n = PySequence_Length(obj);
    if (n < 0) return -1;
    if ((uint32_t)n != expected_dim) {
        PyErr_Format(PyExc_ValueError, "vector dimension mismatch: expected %u, got %zd",
                     expected_dim, n);
        return -1;
    }

    float *v = (float *)malloc((size_t)expected_dim * sizeof(float));
    if (!v) { PyErr_NoMemory(); return -1; }

    int is_list = PyList_Check(obj);
    int is_tuple = PyTuple_Check(obj);

    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = NULL;
        if (is_list) {
            item = PyList_GetItem(obj, i);
            Py_XINCREF(item);
        } else if (is_tuple) {
            item = PyTuple_GetItem(obj, i);
            Py_XINCREF(item);
        } else {
            item = PySequence_GetItem(obj, i);
        }
        if (!item) {
            free(v);
            return -1;
        }
        double val = PyFloat_AsDouble(item);
        Py_DECREF(item);
        if (val == -1.0 && PyErr_Occurred()) {
            free(v);
            return -1;
        }
        v[i] = (float)val;
    }

    *out_vec = v;
    return 0;
}

static void free_meta_array(hl_meta_entry_t *arr, size_t count) {
    if (!arr) return;
    for (size_t i = 0; i < count; i++) {
        free((void *)arr[i].key);
        if (arr[i].type == HL_META_STR) {
            free((void *)arr[i].val.str_val);
        }
    }
    free(arr);
}

static int py_fill_meta_value(PyObject *val, hl_meta_entry_t *entry) {
    if (PyBool_Check(val)) {
        entry->type = HL_META_BOOL;
        entry->val.bool_val = (val == Py_True) ? 1 : 0;
        return 0;
    }
    if (PyLong_Check(val)) {
        long long iv = PyLong_AsLongLong(val);
        if (iv == -1 && PyErr_Occurred()) return -1;
        entry->type = HL_META_INT;
        entry->val.int_val = (int64_t)iv;
        return 0;
    }
    if (PyFloat_Check(val)) {
        entry->type = HL_META_FLOAT;
        entry->val.float_val = PyFloat_AsDouble(val);
        return 0;
    }
    if (PyUnicode_Check(val)) {
        char *s = py_str_to_c(val);
        if (!s) return -1;
        entry->type = HL_META_STR;
        entry->val.str_val = s;
        return 0;
    }
    PyErr_SetString(PyExc_TypeError, "metadata values must be str, int, float, or bool");
    return -1;
}

static int py_parse_meta(PyObject *dict, hl_meta_entry_t **out_meta, size_t *out_count) {
    *out_meta = NULL;
    *out_count = 0;
    if (!dict || dict == Py_None) return 0;
    if (!PyDict_Check(dict)) {
        PyErr_SetString(PyExc_TypeError, "meta must be a dict or None");
        return -1;
    }
    Py_ssize_t n = PyDict_Size(dict);
    if (n == 0) return 0;

    hl_meta_entry_t *arr = (hl_meta_entry_t *)calloc((size_t)n, sizeof(hl_meta_entry_t));
    if (!arr) { PyErr_NoMemory(); return -1; }

    PyObject *key = NULL, *val = NULL;
    Py_ssize_t pos = 0;
    size_t idx = 0;
    while (PyDict_Next(dict, &pos, &key, &val)) {
        char *k = py_str_to_c(key);
        if (!k) {
            free_meta_array(arr, idx);
            return -1;
        }
        arr[idx].key = k;
        if (py_fill_meta_value(val, &arr[idx]) < 0) {
            free_meta_array(arr, idx + 1);
            return -1;
        }
        idx++;
    }

    *out_meta = arr;
    *out_count = idx;
    return 0;
}

static PyObject *meta_to_pydict(const hl_meta_entry_t *meta, size_t count) {
    PyObject *d = PyDict_New();
    if (!d) return NULL;
    for (size_t i = 0; i < count; i++) {
        PyObject *k = PyUnicode_FromString(meta[i].key);
        PyObject *v = NULL;
        switch (meta[i].type) {
            case HL_META_STR:
                v = PyUnicode_FromString(meta[i].val.str_val);
                break;
            case HL_META_INT:
                v = PyLong_FromLongLong((long long)meta[i].val.int_val);
                break;
            case HL_META_FLOAT:
                v = PyFloat_FromDouble(meta[i].val.float_val);
                break;
            case HL_META_BOOL:
                v = PyBool_FromLong(meta[i].val.bool_val);
                break;
        }
        if (!k || !v || PyDict_SetItem(d, k, v) < 0) {
            Py_XDECREF(k);
            Py_XDECREF(v);
            Py_DECREF(d);
            return NULL;
        }
        Py_DECREF(k);
        Py_DECREF(v);
    }
    return d;
}

typedef struct {
    hl_filter_cond_t *conds;
    size_t count;
    size_t cap;
} py_filter_list_t;

static void free_filter_list(py_filter_list_t *fl) {
    if (!fl || !fl->conds) return;
    for (size_t i = 0; i < fl->count; i++) {
        free((void *)fl->conds[i].key);
        if (fl->conds[i].op == HL_OP_IN) {
            free_meta_array((hl_meta_entry_t *)fl->conds[i].in_values, fl->conds[i].in_count);
        } else if (fl->conds[i].type == HL_META_STR) {
            free((void *)fl->conds[i].val.str_val);
        }
    }
    free(fl->conds);
    fl->conds = NULL;
    fl->count = 0;
    fl->cap = 0;
}

static int push_filter_cond(py_filter_list_t *fl, const hl_filter_cond_t *c) {
    if (fl->count == fl->cap) {
        size_t nc = fl->cap ? fl->cap * 2 : 8;
        hl_filter_cond_t *next = (hl_filter_cond_t *)realloc(fl->conds, nc * sizeof(hl_filter_cond_t));
        if (!next) { PyErr_NoMemory(); return -1; }
        fl->conds = next;
        fl->cap = nc;
    }
    fl->conds[fl->count++] = *c;
    return 0;
}

static int parse_op_name(const char *op_str, hl_filter_op_t *out_op) {
    if (strcmp(op_str, "$eq") == 0) { *out_op = HL_OP_EQ; return 0; }
    if (strcmp(op_str, "$ne") == 0) { *out_op = HL_OP_NE; return 0; }
    if (strcmp(op_str, "$gt") == 0) { *out_op = HL_OP_GT; return 0; }
    if (strcmp(op_str, "$gte") == 0) { *out_op = HL_OP_GTE; return 0; }
    if (strcmp(op_str, "$lt") == 0) { *out_op = HL_OP_LT; return 0; }
    if (strcmp(op_str, "$lte") == 0) { *out_op = HL_OP_LTE; return 0; }
    if (strcmp(op_str, "$in") == 0) { *out_op = HL_OP_IN; return 0; }
    if (strcmp(op_str, "$prefix") == 0) { *out_op = HL_OP_PREFIX; return 0; }
    if (strcmp(op_str, "$contains") == 0) { *out_op = HL_OP_CONTAINS; return 0; }
    if (strcmp(op_str, "$exists") == 0) { *out_op = HL_OP_EXISTS; return 0; }
    PyErr_Format(PyExc_ValueError, "unsupported filter operator: %s", op_str);
    return -1;
}

static int py_parse_filters(PyObject *where, py_filter_list_t *out) {
    memset(out, 0, sizeof(*out));
    if (!where || where == Py_None) return 0;
    if (!PyDict_Check(where)) {
        PyErr_SetString(PyExc_TypeError, "where must be a dict or None");
        return -1;
    }

    PyObject *key = NULL, *val = NULL;
    Py_ssize_t pos = 0;
    while (PyDict_Next(where, &pos, &key, &val)) {
        if (PyDict_Check(val)) {
            PyObject *op_k = NULL, *op_v = NULL;
            Py_ssize_t op_pos = 0;
            while (PyDict_Next(val, &op_pos, &op_k, &op_v)) {
                char *op_s = py_str_to_c(op_k);
                if (!op_s) { free_filter_list(out); return -1; }
                hl_filter_op_t op;
                int ok = parse_op_name(op_s, &op);
                free(op_s);
                if (ok < 0) { free_filter_list(out); return -1; }

                char *field_key = py_str_to_c(key);
                if (!field_key) { free_filter_list(out); return -1; }

                hl_filter_cond_t cond;
                memset(&cond, 0, sizeof(cond));
                cond.key = field_key;
                cond.op = op;

                if (op == HL_OP_IN) {
                    if (!PySequence_Check(op_v) || PyUnicode_Check(op_v) || PyBytes_Check(op_v)) {
                        free(field_key);
                        free_filter_list(out);
                        PyErr_SetString(PyExc_TypeError, "$in value must be a list or tuple");
                        return -1;
                    }
                    Py_ssize_t n = PySequence_Length(op_v);
                    if (n < 0) { free(field_key); free_filter_list(out); return -1; }
                    hl_meta_entry_t *vals = NULL;
                    if (n > 0) {
                        vals = (hl_meta_entry_t *)calloc((size_t)n, sizeof(hl_meta_entry_t));
                        if (!vals) { free(field_key); free_filter_list(out); PyErr_NoMemory(); return -1; }
                        for (Py_ssize_t i = 0; i < n; i++) {
                            PyObject *it = PySequence_GetItem(op_v, i);
                            if (!it || py_fill_meta_value(it, &vals[i]) < 0) {
                                Py_XDECREF(it);
                                free_meta_array(vals, (size_t)n);
                                free(field_key);
                                free_filter_list(out);
                                return -1;
                            }
                            Py_DECREF(it);
                        }
                    }
                    cond.in_values = vals;
                    cond.in_count = (size_t)n;
                } else {
                    hl_meta_entry_t tmp;
                    memset(&tmp, 0, sizeof(tmp));
                    if (py_fill_meta_value(op_v, &tmp) < 0) {
                        free(field_key);
                        free_filter_list(out);
                        return -1;
                    }
                    cond.type = tmp.type;
                    memcpy(&cond.val, &tmp.val, sizeof(cond.val));
                }

                if (push_filter_cond(out, &cond) < 0) {
                    free(field_key);
                    if (cond.op == HL_OP_IN) {
                        free_meta_array((hl_meta_entry_t *)cond.in_values, cond.in_count);
                    } else if (cond.type == HL_META_STR) {
                        free((void *)cond.val.str_val);
                    }
                    free_filter_list(out);
                    return -1;
                }
            }
        } else {
            char *field_key = py_str_to_c(key);
            if (!field_key) { free_filter_list(out); return -1; }
            hl_meta_entry_t tmp;
            memset(&tmp, 0, sizeof(tmp));
            if (py_fill_meta_value(val, &tmp) < 0) {
                free(field_key);
                free_filter_list(out);
                return -1;
            }
            hl_filter_cond_t cond;
            memset(&cond, 0, sizeof(cond));
            cond.key = field_key;
            cond.op = HL_OP_EQ;
            cond.type = tmp.type;
            memcpy(&cond.val, &tmp.val, sizeof(cond.val));
            if (push_filter_cond(out, &cond) < 0) {
                free(field_key);
                if (cond.type == HL_META_STR) free((void *)cond.val.str_val);
                free_filter_list(out);
                return -1;
            }
        }
    }

    return 0;
}

/* ---------- PyHybridDB Methods ---------- */

static int ensure_open(PyHybridDB *self) {
    if (!self->db) {
        PyErr_SetString(PyExc_RuntimeError, "database is closed");
        return -1;
    }
    return 0;
}

static void PyHybridDB_dealloc(PyHybridDB *self) {
    if (self->db) {
        hl_close(self->db);
        self->db = NULL;
    }
    PyTypeObject *tp = Py_TYPE(self);
    freefunc free_fn = (freefunc)PyType_GetSlot(tp, Py_tp_free);
    free_fn(self);
    Py_DECREF(tp);
}

static int PyHybridDB_init(PyHybridDB *self, PyObject *args, PyObject *kwds) {
    static char *kwlist[] = {"path", "dim", "quantize", NULL};
    const char *path = ":memory:";
    unsigned int dim = 0;
    const char *quant_str = "f32";

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|sIs", kwlist, &path, &dim, &quant_str)) {
        return -1;
    }

    hl_quant_t q = HL_QUANT_F32;
    if (strcmp(quant_str, "f32") == 0 || strcmp(quant_str, "float32") == 0) {
        q = HL_QUANT_F32;
    } else if (strcmp(quant_str, "int8") == 0 || strcmp(quant_str, "i8") == 0) {
        q = HL_QUANT_INT8;
    } else {
        PyErr_SetString(PyExc_ValueError, "quantize must be 'f32' or 'int8'");
        return -1;
    }

    if (self->db) {
        hl_close(self->db);
        self->db = NULL;
    }

    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_open(path, (uint32_t)dim, q, &self->db);
    Py_END_ALLOW_THREADS

    if (st != HL_OK) {
        set_hl_error(st);
        return -1;
    }
    return 0;
}

static PyObject *PyHybridDB_close(PyHybridDB *self, PyObject *Py_UNUSED(ignored)) {
    if (self->db) {
        hl_close(self->db);
        self->db = NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_upsert(PyHybridDB *self, PyObject *args, PyObject *kwds) {
    if (ensure_open(self) < 0) return NULL;
    static char *kwlist[] = {"id", "text", "vector", "meta", "timestamp", NULL};
    const char *id = NULL;
    const char *text = "";
    PyObject *vec_obj = Py_None;
    PyObject *meta_obj = Py_None;
    double timestamp = 0.0;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "s|sOOd", kwlist,
                                     &id, &text, &vec_obj, &meta_obj, &timestamp)) {
        return NULL;
    }

    hl_stats_t stats;
    hl_stats(self->db, &stats);

    float *vec = NULL;
    if (py_parse_vector(vec_obj, stats.dim, &vec) < 0) return NULL;

    hl_meta_entry_t *meta = NULL;
    size_t meta_count = 0;
    if (py_parse_meta(meta_obj, &meta, &meta_count) < 0) {
        free(vec);
        return NULL;
    }

    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_upsert(self->db, id, text, vec, meta, meta_count, timestamp);
    Py_END_ALLOW_THREADS

    free(vec);
    free_meta_array(meta, meta_count);

    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_get(PyHybridDB *self, PyObject *args) {
    if (ensure_open(self) < 0) return NULL;
    const char *id = NULL;
    if (!PyArg_ParseTuple(args, "s", &id)) return NULL;

    hl_doc_view_t doc;
    hl_status_t st = hl_get(self->db, id, &doc);
    if (st == HL_ERR_NOT_FOUND) {
        Py_RETURN_NONE;
    }
    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }

    PyObject *res = PyDict_New();
    if (!res) { hl_free_doc(&doc); return NULL; }

    PyObject *py_id = PyUnicode_FromString(doc.id);
    PyObject *py_text = PyUnicode_FromString(doc.text);
    PyObject *py_ts = PyFloat_FromDouble(doc.timestamp);
    PyObject *py_meta = meta_to_pydict(doc.meta, doc.meta_count);
    PyObject *py_vec = NULL;
    if (doc.has_vector && doc.vector) {
        py_vec = PyList_New((Py_ssize_t)doc.dim);
        if (py_vec) {
            for (uint32_t i = 0; i < doc.dim; i++) {
                PyObject *f = PyFloat_FromDouble((double)doc.vector[i]);
                if (!f) { Py_DECREF(py_vec); py_vec = NULL; break; }
                PyList_SetItem(py_vec, (Py_ssize_t)i, f);
            }
        }
    } else {
        Py_INCREF(Py_None);
        py_vec = Py_None;
    }

    hl_free_doc(&doc);

    if (!py_id || !py_text || !py_ts || !py_meta || !py_vec ||
        PyDict_SetItemString(res, "id", py_id) < 0 ||
        PyDict_SetItemString(res, "text", py_text) < 0 ||
        PyDict_SetItemString(res, "timestamp", py_ts) < 0 ||
        PyDict_SetItemString(res, "meta", py_meta) < 0 ||
        PyDict_SetItemString(res, "vector", py_vec) < 0) {
        Py_XDECREF(py_id);
        Py_XDECREF(py_text);
        Py_XDECREF(py_ts);
        Py_XDECREF(py_meta);
        Py_XDECREF(py_vec);
        Py_DECREF(res);
        return NULL;
    }

    Py_DECREF(py_id);
    Py_DECREF(py_text);
    Py_DECREF(py_ts);
    Py_DECREF(py_meta);
    Py_DECREF(py_vec);
    return res;
}

static PyObject *PyHybridDB_delete(PyHybridDB *self, PyObject *args) {
    if (ensure_open(self) < 0) return NULL;
    const char *id = NULL;
    if (!PyArg_ParseTuple(args, "s", &id)) return NULL;

    int deleted = 0;
    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_delete(self->db, id, &deleted);
    Py_END_ALLOW_THREADS

    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }
    return PyBool_FromLong(deleted);
}

static PyObject *PyHybridDB_search(PyHybridDB *self, PyObject *args, PyObject *kwds) {
    if (ensure_open(self) < 0) return NULL;
    static char *kwlist[] = {
        "query", "vector", "where", "mode", "alpha", "rrf_k",
        "half_life_days", "now", "top_k", "nprobe", NULL
    };

    const char *query = NULL;
    PyObject *vec_obj = Py_None;
    PyObject *where_obj = Py_None;
    const char *mode_str = "rrf";
    double alpha = 0.5;
    double rrf_k = 60.0;
    double half_life_days = 0.0;
    double now_ts = 0.0;
    Py_ssize_t top_k = 10;
    unsigned int nprobe = 0;

    if (!PyArg_ParseTupleAndKeywords(
            args, kwds, "|zOOsddddnI", kwlist,
            &query, &vec_obj, &where_obj, &mode_str, &alpha, &rrf_k,
            &half_life_days, &now_ts, &top_k, &nprobe)) {
        return NULL;
    }

    hl_fusion_t fusion = HL_FUSION_RRF;
    if (strcmp(mode_str, "rrf") == 0) {
        fusion = HL_FUSION_RRF;
    } else if (strcmp(mode_str, "weighted") == 0) {
        fusion = HL_FUSION_WEIGHTED;
    } else {
        PyErr_SetString(PyExc_ValueError, "mode must be 'rrf' or 'weighted'");
        return NULL;
    }

    hl_stats_t stats;
    hl_stats(self->db, &stats);

    float *qvec = NULL;
    if (py_parse_vector(vec_obj, stats.dim, &qvec) < 0) return NULL;

    py_filter_list_t fl;
    if (py_parse_filters(where_obj, &fl) < 0) {
        free(qvec);
        return NULL;
    }

    hl_search_params_t params;
    memset(&params, 0, sizeof(params));
    params.query_text = query;
    params.query_vector = qvec;
    params.filters = fl.conds;
    params.filter_count = fl.count;
    params.fusion = fusion;
    params.alpha = alpha;
    params.rrf_k = rrf_k;
    params.half_life_days = half_life_days;
    params.now_ts = now_ts;
    params.top_k = top_k > 0 ? (size_t)top_k : 10;
    params.nprobe = (uint32_t)nprobe;

    hl_search_hit_t *hits = NULL;
    size_t nhits = 0;
    hl_status_t st;

    Py_BEGIN_ALLOW_THREADS
    st = hl_search(self->db, &params, &hits, &nhits);
    Py_END_ALLOW_THREADS

    free(qvec);
    free_filter_list(&fl);

    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }

    PyObject *list = PyList_New((Py_ssize_t)nhits);
    if (!list) {
        hl_free_hits(hits, nhits);
        return NULL;
    }

    for (size_t i = 0; i < nhits; i++) {
        PyObject *item = PyDict_New();
        PyObject *p_id = PyUnicode_FromString(hits[i].id);
        PyObject *p_text = PyUnicode_FromString(hits[i].text);
        PyObject *p_score = PyFloat_FromDouble(hits[i].score);
        PyObject *p_bm25 = PyFloat_FromDouble(hits[i].bm25_score);
        PyObject *p_vec = PyFloat_FromDouble(hits[i].vector_score);
        PyObject *p_ts = PyFloat_FromDouble(hits[i].timestamp);
        PyObject *p_meta = meta_to_pydict(hits[i].meta, hits[i].meta_count);

        if (!item || !p_id || !p_text || !p_score || !p_bm25 || !p_vec || !p_ts || !p_meta ||
            PyDict_SetItemString(item, "id", p_id) < 0 ||
            PyDict_SetItemString(item, "text", p_text) < 0 ||
            PyDict_SetItemString(item, "score", p_score) < 0 ||
            PyDict_SetItemString(item, "bm25_score", p_bm25) < 0 ||
            PyDict_SetItemString(item, "vector_score", p_vec) < 0 ||
            PyDict_SetItemString(item, "timestamp", p_ts) < 0 ||
            PyDict_SetItemString(item, "meta", p_meta) < 0) {
            Py_XDECREF(item);
            Py_XDECREF(p_id); Py_XDECREF(p_text); Py_XDECREF(p_score);
            Py_XDECREF(p_bm25); Py_XDECREF(p_vec); Py_XDECREF(p_ts); Py_XDECREF(p_meta);
            Py_DECREF(list);
            hl_free_hits(hits, nhits);
            return NULL;
        }
        Py_DECREF(p_id); Py_DECREF(p_text); Py_DECREF(p_score);
        Py_DECREF(p_bm25); Py_DECREF(p_vec); Py_DECREF(p_ts); Py_DECREF(p_meta);
        PyList_SetItem(list, (Py_ssize_t)i, item);
    }

    hl_free_hits(hits, nhits);
    return list;
}

static PyObject *PyHybridDB_build_index(PyHybridDB *self, PyObject *args, PyObject *kwds) {
    if (ensure_open(self) < 0) return NULL;
    static char *kwlist[] = {"nlist", "nprobe", "max_iters", NULL};
    unsigned int nlist = 0;
    unsigned int nprobe = 0;
    unsigned int max_iters = 12;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|III", kwlist,
                                     &nlist, &nprobe, &max_iters)) {
        return NULL;
    }

    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_build_index(self->db, (uint32_t)nlist, (uint32_t)nprobe, (uint32_t)max_iters);
    Py_END_ALLOW_THREADS

    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_drop_index(PyHybridDB *self, PyObject *Py_UNUSED(ignored)) {
    if (ensure_open(self) < 0) return NULL;
    hl_drop_index(self->db);
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_begin_batch(PyHybridDB *self, PyObject *Py_UNUSED(ignored)) {
    if (ensure_open(self) < 0) return NULL;
    hl_status_t st = hl_begin_batch(self->db);
    if (st != HL_OK) { set_hl_error(st); return NULL; }
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_end_batch(PyHybridDB *self, PyObject *Py_UNUSED(ignored)) {
    if (ensure_open(self) < 0) return NULL;
    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_end_batch(self->db);
    Py_END_ALLOW_THREADS
    if (st != HL_OK) { set_hl_error(st); return NULL; }
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_list_ids(PyHybridDB *self, PyObject *args, PyObject *kwds) {
    if (ensure_open(self) < 0) return NULL;
    static char *kwlist[] = {"where", "offset", "limit", NULL};
    PyObject *where_obj = Py_None;
    Py_ssize_t offset = 0;
    Py_ssize_t limit = 0;

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|Onn", kwlist, &where_obj, &offset, &limit)) {
        return NULL;
    }

    py_filter_list_t fl;
    if (py_parse_filters(where_obj, &fl) < 0) return NULL;

    char **ids = NULL;
    size_t count = 0;
    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_list_ids(
        self->db,
        fl.conds,
        fl.count,
        offset > 0 ? (size_t)offset : 0,
        limit > 0 ? (size_t)limit : 0,
        &ids,
        &count
    );
    Py_END_ALLOW_THREADS

    free_filter_list(&fl);
    if (st != HL_OK) { set_hl_error(st); return NULL; }

    PyObject *list = PyList_New((Py_ssize_t)count);
    if (!list) { hl_free_ids(ids, count); return NULL; }
    for (size_t i = 0; i < count; i++) {
        PyObject *s = PyUnicode_FromString(ids[i]);
        if (!s) {
            Py_DECREF(list);
            hl_free_ids(ids, count);
            return NULL;
        }
        PyList_SetItem(list, (Py_ssize_t)i, s);
    }
    hl_free_ids(ids, count);
    return list;
}

static PyObject *PyHybridDB_compact(PyHybridDB *self, PyObject *Py_UNUSED(ignored)) {
    if (ensure_open(self) < 0) return NULL;
    hl_status_t st;
    Py_BEGIN_ALLOW_THREADS
    st = hl_compact(self->db);
    Py_END_ALLOW_THREADS
    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }
    Py_RETURN_NONE;
}

static PyObject *PyHybridDB_stats(PyHybridDB *self, PyObject *Py_UNUSED(ignored)) {
    if (ensure_open(self) < 0) return NULL;
    hl_stats_t s;
    hl_status_t st = hl_stats(self->db, &s);
    if (st != HL_OK) {
        set_hl_error(st);
        return NULL;
    }
    return Py_BuildValue(
        "{s:K, s:K, s:K, s:K, s:I, s:s, s:K, s:O, s:I, s:I}",
        "doc_count", (unsigned long long)s.doc_count,
        "total_slots", (unsigned long long)s.total_slots,
        "dead_slots", (unsigned long long)s.dead_slots,
        "unique_terms", (unsigned long long)s.unique_terms,
        "dim", s.dim,
        "quantize", s.quantize == HL_QUANT_INT8 ? "int8" : "f32",
        "file_size_bytes", (unsigned long long)s.file_size_bytes,
        "ivf_built", s.ivf_built ? Py_True : Py_False,
        "ivf_nlist", s.ivf_nlist,
        "ivf_nprobe", s.ivf_nprobe
    );
}

static Py_ssize_t PyHybridDB_len(PyHybridDB *self) {
    if (!self->db) return 0;
    return (Py_ssize_t)hl_count(self->db);
}

static PyMethodDef PyHybridDB_methods[] = {
    {"close",       (PyCFunction)(void (*)(void))PyHybridDB_close,       METH_NOARGS,                 "Close the database."},
    {"upsert",      (PyCFunction)(void (*)(void))PyHybridDB_upsert,      METH_VARARGS | METH_KEYWORDS,"Insert or update a document."},
    {"get",         (PyCFunction)(void (*)(void))PyHybridDB_get,         METH_VARARGS,                "Get a document by id."},
    {"delete",      (PyCFunction)(void (*)(void))PyHybridDB_delete,      METH_VARARGS,                "Delete a document by id."},
    {"search",      (PyCFunction)(void (*)(void))PyHybridDB_search,      METH_VARARGS | METH_KEYWORDS,"Run hybrid BM25 + vector search."},
    {"build_index", (PyCFunction)(void (*)(void))PyHybridDB_build_index, METH_VARARGS | METH_KEYWORDS,"Build IVF approximate vector index."},
    {"drop_index",  (PyCFunction)(void (*)(void))PyHybridDB_drop_index,  METH_NOARGS,                 "Drop IVF index and use exact scan."},
    {"begin_batch", (PyCFunction)(void (*)(void))PyHybridDB_begin_batch, METH_NOARGS,                 "Defer WAL flush until end_batch."},
    {"end_batch",   (PyCFunction)(void (*)(void))PyHybridDB_end_batch,   METH_NOARGS,                 "Flush deferred WAL writes."},
    {"list_ids",    (PyCFunction)(void (*)(void))PyHybridDB_list_ids,    METH_VARARGS | METH_KEYWORDS,"List document IDs matching optional filter."},
    {"compact",     (PyCFunction)(void (*)(void))PyHybridDB_compact,     METH_NOARGS,                 "Compact WAL file and in-memory slots."},
    {"stats",       (PyCFunction)(void (*)(void))PyHybridDB_stats,       METH_NOARGS,                 "Return database statistics."},
    {NULL, NULL, 0, NULL}
};

static PyType_Slot PyHybridDB_slots[] = {
    {Py_tp_dealloc, PyHybridDB_dealloc},
    {Py_tp_init,    PyHybridDB_init},
    {Py_tp_methods, PyHybridDB_methods},
    {Py_tp_new,     PyType_GenericNew},
    {Py_sq_length,  PyHybridDB_len},
    {0, NULL}
};

static PyType_Spec PyHybridDB_spec = {
    "hybrilite._core.NativeDB",
    sizeof(PyHybridDB),
    0,
    Py_TPFLAGS_DEFAULT,
    PyHybridDB_slots,
};

static PyModuleDef core_module = {
    PyModuleDef_HEAD_INIT,
    "_core",
    "HybriLite C99 embedded hybrid search engine core.",
    -1,
    NULL,
    NULL,
    NULL,
    NULL,
    NULL
};

PyMODINIT_FUNC PyInit__core(void) {
    PyObject *m = PyModule_Create(&core_module);
    if (!m) return NULL;

    PyObject *db_type = PyType_FromSpec(&PyHybridDB_spec);
    if (!db_type) {
        Py_DECREF(m);
        return NULL;
    }

    if (PyModule_AddObject(m, "NativeDB", db_type) < 0) {
        Py_DECREF(db_type);
        Py_DECREF(m);
        return NULL;
    }

    return m;
}
