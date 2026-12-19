#include "qrt_net.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define NET_META "net.meta"
#define NET_VERSION 1
#define NET_ALIGN 64
#define NET_INT_MAX 2147483647LL
#define NET_ERR 1024

typedef struct {
    const char *name;
    int is_const;
    uint32_t off;
    uint32_t bytes;
} net_obj;

typedef struct {
    int kind;
    int ln;
    const char *name;
    int call;
    int nbind;
    const char **bkey, **bval;
    int *obj;
    int nptr;
    qrt_net_glue_args g;
    const char *src, *dst, *a, *b, *bias;
    int src_o, dst_o, a_o, b_o, bias_o;
} net_step;

struct qrt_net {
    char *text;
    uint32_t arena, weights;
    const char *in_name, *out_name;
    uint32_t in_c, in_h, in_w, out_c, out_h, out_w;
    int in_rec;
    int in_o, out_o;
    net_obj *objs;
    int n_objs, cap_objs;
    net_step *steps;
    int n_steps, cap_steps;
    const qrt_pack *pack;
};

struct qrt_net_inst {
    qrt_rt *rt;
    // net
    const qrt_net *net;
    qrt_buf arena;
    qrt_buf weights;
    int failed;
    int drain_mode;
    int drained;
    char err[NET_ERR];
};

static const char *const GLUE_NAMES[QRT_NET_NGLUE] = {"bias_fill", "to_rec", "to_blk", "from_blk", "copy", "add"};
static const char *const GLUE_KEYS[QRT_NET_NGLUE][8] = {
    {"dst", "bias", "rows", "cols", NULL},
    {"src", "dst", "c", "h", "w", "cstride", "clip", NULL},
    {"src", "dst", "c", "h", "w", "cstride", "clip", NULL},
    {"src", "dst", "c", "h", "w", NULL},
    {"src", "dst", "c", "p", "cstride", "clip", NULL},
    {"a", "b", "dst", "c", "p", "cstride_a", "cstride_b", NULL},
};
static const char *const GLUE_KEYS_TEXT[QRT_NET_NGLUE] = {"dst bias rows cols", "src dst c h w cstride clip", "src dst c h w cstride clip",
                                                          "src dst c h w", "src dst c p cstride clip", "a b dst c p cstride_a cstride_b"};

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int efail(char *err, size_t errlen, int rc, const char *fmt, ...)
{
    va_list ap;
    if (err && errlen) {
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return rc;
}

static int is_ws(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\v' || c == '\f' || c == '\n';
}

static int net_int(char *err, size_t errlen, int ln, const char *tok, const char *what, long long lo, long long *out)
{
    const char *p = tok;
    size_t nd;
    long long v = 0;
    if (*p == '-') p++;
    nd = strlen(p);
    if (nd == 0 || strspn(p, "0123456789") != nd) return efail(err, errlen, QRT_EFORMAT, "line %d: %s is not an integer: %s", ln, what, tok);
    if (nd > 10) return efail(err, errlen, QRT_EFORMAT, "line %d: %s is out of range: %s", ln, what, tok);
    for (; *p; p++) v = v * 10 + (*p - '0');
    if (tok[0] == '-') v = -v;
    if (v < lo || v > NET_INT_MAX) return efail(err, errlen, QRT_EFORMAT, "line %d: %s is out of range: %s", ln, what, tok);
    *out = v;
    return 0;
}

static int find_obj(const qrt_net *net, const char *name)
{
    int i;
    for (i = 0; i < net->n_objs; i++)
        if (!strcmp(net->objs[i].name, name)) return i;
    return -1;
}

static int split_pair(char *err, size_t errlen, int ln, char *tok, const char **key, const char **val)
{
    char *eq = strchr(tok, '=');
    if (!eq) return efail(err, errlen, QRT_EFORMAT, "line %d: argument %s is not of the form name=value", ln, tok);
    *eq = 0;
    *key = tok;
    *val = eq + 1;
    return 0;
}

static int grow(void **p, int *cap, int n, size_t size)
{
    void *q;
    int c;
    if (n <= *cap) return 0;
    c = *cap ? *cap * 2 : 64;
    while (c < n) c *= 2;
    q = realloc(*p, (size_t)c * size);
    if (!q) return QRT_ENOMEM;
    *p = q;
    *cap = c;
    return 0;
}

static int parse_glue(char *err, size_t errlen, int ln, int kind, int k, char **tok, int nt, net_step *s)
{
    const char *const *keys = GLUE_KEYS[kind - 1];
    const char *key[16], *val[16];
    int i, n = 0, rc;
    long long v;
    for (i = 0; i < nt; i++) {
        const char *kk = NULL, *vv = NULL;
        if ((rc = split_pair(err, errlen, ln, tok[i], &kk, &vv))) return rc;
        if (i < 16) {
            key[i] = kk;
            val[i] = vv;
        }
    }
    while (keys[n]) n++;
    if (nt != n) goto order;
    for (i = 0; i < n; i++)
        if (strcmp(key[i], keys[i])) goto order;
    memset(s, 0, sizeof *s);
    s->kind = kind;
    s->ln = ln;
    s->g.kind = kind;
    for (i = 0; i < n; i++) {
        const char *kk = keys[i];
        if (!strcmp(kk, "src")) s->src = val[i];
        else if (!strcmp(kk, "dst")) s->dst = val[i];
        else if (!strcmp(kk, "a")) s->a = val[i];
        else if (!strcmp(kk, "b")) s->b = val[i];
        else if (!strcmp(kk, "bias")) s->bias = val[i];
        else {
            if ((rc = net_int(err, errlen, ln, val[i], kk, strcmp(kk, "clip") ? 1 : 0, &v))) return rc;
            if (!strcmp(kk, "clip") && v > 1) return efail(err, errlen, QRT_EFORMAT, "line %d: clip is out of range: %s", ln, val[i]);
            if (!strcmp(kk, "c")) s->g.c = (int32_t)v;
            else if (!strcmp(kk, "h")) s->g.h = (int32_t)v;
            else if (!strcmp(kk, "w")) s->g.w = (int32_t)v;
            else if (!strcmp(kk, "p")) s->g.p = (int32_t)v;
            else if (!strcmp(kk, "cstride") || !strcmp(kk, "cstride_a")) s->g.cstride = (int32_t)v;
            else if (!strcmp(kk, "cstride_b")) s->g.cstride_b = (int32_t)v;
            else if (!strcmp(kk, "clip")) s->g.clip = (int32_t)v;
            else if (!strcmp(kk, "rows")) s->g.rows = (int32_t)v;
            else s->g.cols = (int32_t)v;
        }
    }
    return 0;
order:
    return efail(err, errlen, QRT_EFORMAT, "glue %s (step %d): the argument names differ from %s", GLUE_NAMES[kind - 1], k, GLUE_KEYS_TEXT[kind - 1]);
}

static int fields_of(const char *rec)
{
    if (!strcmp(rec, "arena") || !strcmp(rec, "weights")) return 2;
    if (!strcmp(rec, "input") || !strcmp(rec, "output")) return 5;
    if (!strcmp(rec, "blob") || !strcmp(rec, "const")) return 6;
    return 0;
}

static int glue_extents(const net_step *s, const char **names, int *objs, long long *words)
{
    const qrt_net_glue_args *g = &s->g;
    switch (s->kind) {
    case QRT_GLUE_BIAS_FILL:
        names[0] = "dst", objs[0] = s->dst_o, words[0] = (long long)g->rows * g->cols;
        names[1] = "bias", objs[1] = s->bias_o, words[1] = g->rows;
        return 2;
    case QRT_GLUE_TO_REC:
    case QRT_GLUE_TO_BLK:
        names[0] = "src", objs[0] = s->src_o, words[0] = (long long)(g->c - 1) * g->cstride + (long long)g->h * g->w;
        names[1] = "dst", objs[1] = s->dst_o, words[1] = (long long)g->c * (g->h + 2) * (g->w + 2);
        return 2;
    case QRT_GLUE_FROM_BLK:
        names[0] = "src", objs[0] = s->src_o, words[0] = (long long)g->c * g->h * g->w;
        names[1] = "dst", objs[1] = s->dst_o, words[1] = (long long)g->c * g->h * g->w;
        return 2;
    case QRT_GLUE_COPY:
        names[0] = "src", objs[0] = s->src_o, words[0] = (long long)(g->c - 1) * g->cstride + g->p;
        names[1] = "dst", objs[1] = s->dst_o, words[1] = (long long)g->c * g->p;
        return 2;
    default:
        names[0] = "a", objs[0] = s->a_o, words[0] = (long long)(g->c - 1) * g->cstride + g->p;
        names[1] = "b", objs[1] = s->b_o, words[1] = (long long)(g->c - 1) * g->cstride_b + g->p;
        names[2] = "dst", objs[2] = s->dst_o, words[2] = (long long)g->c * g->p;
        return 3;
    }
}

static int bind_glue(const qrt_net *net, net_step *s, char *err, size_t errlen)
{
    const char *const *keys = GLUE_KEYS[s->kind - 1];
    int i;
    for (i = 0; keys[i]; i++) {
        const char *kk = keys[i], *nm;
        int *o, o_i;
        if (!strcmp(kk, "src")) nm = s->src, o = &s->src_o;
        else if (!strcmp(kk, "dst")) nm = s->dst, o = &s->dst_o;
        else if (!strcmp(kk, "a")) nm = s->a, o = &s->a_o;
        else if (!strcmp(kk, "b")) nm = s->b, o = &s->b_o;
        else if (!strcmp(kk, "bias")) nm = s->bias, o = &s->bias_o;
        else continue;
        o_i = find_obj(net, nm);
        if (!strcmp(kk, "bias")) {
            if (o_i < 0 || !net->objs[o_i].is_const) return efail(err, errlen, QRT_EFORMAT, "unknown const: %s", nm);
        } else if (o_i < 0 || net->objs[o_i].is_const) {
            return efail(err, errlen, QRT_EFORMAT, "unknown blob: %s", nm);
        }
        *o = o_i;
    }
    return 0;
}

static int check_call(qrt_net *net, net_step *s, char *err, size_t errlen)
{
    qrt_call_info ci;
    qrt_arg_info *ai;
    int *seen, i, j, n = 0, rc = 0;
    s->call = qrt_pack_find_call(net->pack, s->name);
    if (s->call < 0) return efail(err, errlen, QRT_EFORMAT, "unknown call: %s", s->name);
    qrt_pack_call(net->pack, s->call, &ci);
    ai = calloc((size_t)ci.n_args + 1, sizeof *ai);
    seen = calloc((size_t)ci.n_args + 1, sizeof *seen);
    s->obj = calloc((size_t)ci.n_args + 1, sizeof *s->obj);
    if (!ai || !seen || !s->obj) {
        rc = efail(err, errlen, QRT_ENOMEM, "malloc failed");
        goto out;
    }
    for (j = 0; j < ci.n_args; j++) {
        qrt_arg_info x;
        qrt_pack_arg(net->pack, s->call, j, &x);
        if (x.kind != QRT_KIND_PTR) continue;
        seen[n] = -1;
        ai[n++] = x;
    }
    for (i = 0; i < s->nbind; i++) {
        int a_i = -1, o;
        for (j = 0; j < n; j++)
            if (!strcmp(ai[j].name, s->bkey[i])) a_i = j;
        if (a_i < 0 || seen[a_i] >= 0) {
            rc = efail(err, errlen, QRT_EFORMAT, "call %s: extra binding %s", s->name, s->bkey[i]);
            goto out;
        }
        o = find_obj(net, s->bval[i]);
        if (o < 0) {
            rc = efail(err, errlen, QRT_EFORMAT, "unknown blob or const: %s", s->bval[i]);
            goto out;
        }
        seen[a_i] = o;
    }
    for (j = 0; j < n; j++) {
        const net_obj *ob;
        if (seen[j] < 0) {
            rc = efail(err, errlen, QRT_EFORMAT, "call %s: ptr arg %s is not bound", s->name, ai[j].name);
            goto out;
        }
        ob = &net->objs[seen[j]];
        if ((uint64_t)ob->bytes < (uint64_t)ai[j].count * 4) {
            rc = efail(err, errlen, QRT_EFORMAT, "call %s: %s is bound to %s of %u bytes, smaller than count %u x 4 = %llu bytes", s->name, ai[j].name, ob->name,
                       ob->bytes, ai[j].count, (unsigned long long)ai[j].count * 4);
            goto out;
        }
        s->obj[j] = seen[j];
    }
    s->nptr = n;
out:
    free(ai);
    free(seen);
    return rc;
}

static int check_net(qrt_net *net, char *err, size_t errlen)
{
    int i, k, rc;
    for (i = 0; i < net->n_objs; i++)
        if (!net->objs[i].is_const && (uint64_t)net->objs[i].off + net->objs[i].bytes > net->arena)
            return efail(err, errlen, QRT_EFORMAT, "blob %s is outside the arena", net->objs[i].name);
    for (i = 0; i < net->n_objs; i++)
        if (net->objs[i].is_const && (uint64_t)net->objs[i].off + net->objs[i].bytes > net->weights)
            return efail(err, errlen, QRT_EFORMAT, "const %s is outside the weights region", net->objs[i].name);
    for (i = 0; i < 2; i++) {
        const char *nm = i ? net->out_name : net->in_name;
        int pad = (!i && net->in_rec) ? 2 : 0;
        uint64_t need = (uint64_t)(i ? net->out_c : net->in_c) * ((i ? net->out_h : net->in_h) + pad) * ((i ? net->out_w : net->in_w) + pad) * 4;
        int o = find_obj(net, nm);
        if (o < 0 || net->objs[o].is_const) return efail(err, errlen, QRT_EFORMAT, "unknown blob: %s", nm);
        if (net->objs[o].bytes < need)
            return efail(err, errlen, QRT_EFORMAT, "%s blob %s is %u bytes, smaller than %llu bytes", i ? "output" : "input", nm, net->objs[o].bytes,
                         (unsigned long long)need);
        if (i) net->out_o = o;
        else net->in_o = o;
    }
    for (k = 0; k < net->n_steps; k++) {
        net_step *s = &net->steps[k];
        if (s->kind == QRT_STEP_CALL) {
            if ((rc = check_call(net, s, err, errlen))) return rc;
        } else {
            const char *names[3];
            int objs[3], ne;
            long long words[3];
            if ((rc = bind_glue(net, s, err, errlen))) return rc;
            if (s->kind == QRT_GLUE_TO_BLK && s->g.c % 16) return efail(err, errlen, QRT_EFORMAT, "glue to_blk (step %d): c %d is not a multiple of 16", k, s->g.c);
            ne = glue_extents(s, names, objs, words);
            for (i = 0; i < ne; i++) {
                const net_obj *ob = &net->objs[objs[i]];
                if (words[i] * 4 > (long long)ob->bytes)
                    return efail(err, errlen, QRT_EFORMAT, "glue %s (step %d): the range of %s, %lld bytes, exceeds the size of %s, %u bytes", GLUE_NAMES[s->kind - 1], k,
                                 names[i], words[i] * 4, ob->name, ob->bytes);
            }
        }
    }
    return 0;
}

static int parse_lines(qrt_net *net, char *err, size_t errlen, char ***tokp, int *capp)
{
    char *p = net->text, *line;
    int ln = 0, head = 0, have_arena = 0, have_weights = 0, have_in = 0, have_out = 0, rc;
    long long v;
    while (p) {
        char *nl = strchr(p, '\n'), *e, **tok;
        int nt = 0, ns = 1;
        line = p;
        if (nl) *nl = 0;
        p = nl ? nl + 1 : NULL;
        ln++;
        while (is_ws(*line)) line++;
        e = line + strlen(line);
        while (e > line && is_ws(e[-1])) *--e = 0;
        if (!*line || *line == '#') continue;
        for (e = line; *e; e++) ns += *e == ' ';
        if (grow((void **)tokp, capp, ns, sizeof **tokp)) return efail(err, errlen, QRT_ENOMEM, "malloc failed");
        tok = *tokp;
        tok[nt++] = line;
        for (e = line; *e; e++) {
            if (*e == ' ') {
                *e = 0;
                tok[nt++] = e + 1;
            }
        }
        if (!head) {
            if (strcmp(tok[0], "qnet") || nt != 2) return efail(err, errlen, QRT_EFORMAT, "the first line must be `qnet <version>`");
            if ((rc = net_int(err, errlen, ln, tok[1], "qnet version", 0, &v))) return rc;
            if (v != NET_VERSION) return efail(err, errlen, QRT_EFORMAT, "qnet version %lld is not supported (supported: %d)", v, NET_VERSION);
            head = 1;
            continue;
        }
        if (!strcmp(tok[0], "call") || !strcmp(tok[0], "glue")) {
            if (nt < 2) return efail(err, errlen, QRT_EFORMAT, "line %d: wrong number of fields for %s", ln, tok[0]);
        } else if (fields_of(tok[0])) {
            int want = fields_of(tok[0]), is_io = !strcmp(tok[0], "input") || !strcmp(tok[0], "output");
            if (is_io && nt == want + 1) {
                if (!strcmp(tok[0], "output")) return efail(err, errlen, QRT_EFORMAT, "line %d: output cannot have the layout %s (output has 5 fields; only input takes a layout)", ln, tok[5]);
                if (strcmp(tok[5], "rec")) return efail(err, errlen, QRT_EFORMAT, "line %d: input layout %s is not supported (only rec is)", ln, tok[5]);
            } else if (nt != want) {
                return efail(err, errlen, QRT_EFORMAT, "line %d: wrong number of fields for %s", ln, tok[0]);
            }
        } else {
            return efail(err, errlen, QRT_EFORMAT, "line %d: unknown record %s", ln, tok[0]);
        }
        if (!strcmp(tok[0], "arena") || !strcmp(tok[0], "weights")) {
            int *have = !strcmp(tok[0], "arena") ? &have_arena : &have_weights;
            if (*have) return efail(err, errlen, QRT_EFORMAT, "line %d: duplicate %s", ln, tok[0]);
            if ((rc = net_int(err, errlen, ln, tok[1], tok[0], 0, &v))) return rc;
            *have = 1;
            if (!strcmp(tok[0], "arena")) net->arena = (uint32_t)v;
            else net->weights = (uint32_t)v;
        } else if (!strcmp(tok[0], "input") || !strcmp(tok[0], "output")) {
            int is_in = !strcmp(tok[0], "input"), *have = is_in ? &have_in : &have_out;
            char what[32];
            long long d[3];
            int j;
            if (*have) return efail(err, errlen, QRT_EFORMAT, "line %d: duplicate %s", ln, tok[0]);
            for (j = 0; j < 3; j++) {
                snprintf(what, sizeof what, "%s %c", tok[0], "chw"[j]);
                if ((rc = net_int(err, errlen, ln, tok[2 + j], what, 1, &d[j]))) return rc;
            }
            *have = 1;
            if (is_in) net->in_name = tok[1], net->in_c = (uint32_t)d[0], net->in_h = (uint32_t)d[1], net->in_w = (uint32_t)d[2], net->in_rec = nt == 6;
            else net->out_name = tok[1], net->out_c = (uint32_t)d[0], net->out_h = (uint32_t)d[1], net->out_w = (uint32_t)d[2];
        } else if (!strcmp(tok[0], "blob") || !strcmp(tok[0], "const")) {
            long long off, nb, x;
            net_obj *o;
            if (find_obj(net, tok[1]) >= 0) return efail(err, errlen, QRT_EFORMAT, "duplicate name: %s", tok[1]);
            if ((rc = net_int(err, errlen, ln, tok[2], "offset", 0, &off))) return rc;
            if ((rc = net_int(err, errlen, ln, tok[3], "bytes", 1, &nb))) return rc;
            if (off % NET_ALIGN) return efail(err, errlen, QRT_EFORMAT, "%s offset %lld is not 64-byte aligned", tok[1], off);
            if (!strcmp(tok[0], "blob")) {
                if ((rc = net_int(err, errlen, ln, tok[4], "first", 0, &x))) return rc;
                if ((rc = net_int(err, errlen, ln, tok[5], "last", 0, &x))) return rc;
            }
            if (grow((void **)&net->objs, &net->cap_objs, net->n_objs + 1, sizeof *net->objs)) return efail(err, errlen, QRT_ENOMEM, "malloc failed");
            o = &net->objs[net->n_objs++];
            o->name = tok[1];
            o->is_const = !strcmp(tok[0], "const");
            o->off = (uint32_t)off;
            o->bytes = (uint32_t)nb;
        } else {
            net_step *s;
            int j;
            if (grow((void **)&net->steps, &net->cap_steps, net->n_steps + 1, sizeof *net->steps)) return efail(err, errlen, QRT_ENOMEM, "malloc failed");
            s = &net->steps[net->n_steps];
            if (!strcmp(tok[0], "call")) {
                memset(s, 0, sizeof *s);
                s->kind = QRT_STEP_CALL;
                s->ln = ln;
                s->name = tok[1];
                s->nbind = nt - 2;
                s->bkey = calloc((size_t)(nt > 2 ? nt - 2 : 1), sizeof *s->bkey);
                s->bval = calloc((size_t)(nt > 2 ? nt - 2 : 1), sizeof *s->bval);
                net->n_steps++;
                if (!s->bkey || !s->bval) return efail(err, errlen, QRT_ENOMEM, "malloc failed");
                for (j = 0; j < nt - 2; j++)
                    if ((rc = split_pair(err, errlen, ln, tok[2 + j], &s->bkey[j], &s->bval[j]))) return rc;
            } else {
                int kind = 0;
                for (j = 0; j < QRT_NET_NGLUE; j++)
                    if (!strcmp(tok[1], GLUE_NAMES[j])) kind = j + 1;
                if (!kind) return efail(err, errlen, QRT_EFORMAT, "unknown glue kind: %s", tok[1]);
                if ((rc = parse_glue(err, errlen, ln, kind, net->n_steps, tok + 2, nt - 2, s))) return rc;
                net->n_steps++;
            }
        }
    }
    if (!head) return efail(err, errlen, QRT_EFORMAT, "the first line must be `qnet <version>`");
    if (!have_arena) return efail(err, errlen, QRT_EFORMAT, "missing record arena");
    if (!have_weights) return efail(err, errlen, QRT_EFORMAT, "missing record weights");
    if (!have_in) return efail(err, errlen, QRT_EFORMAT, "missing record input");
    if (!have_out) return efail(err, errlen, QRT_EFORMAT, "missing record output");
    return 0;
}

static int parse_text(qrt_net *net, char *err, size_t errlen)
{
    char **tok = NULL;
    int cap = 0, rc = parse_lines(net, err, errlen, &tok, &cap);
    free(tok);
    return rc;
}

int qrt_net_load(const char *dir, const qrt_pack *pack, qrt_net **out, char *err, size_t errlen)
{
    char path[4096];
    FILE *f;
    long sz;
    qrt_net *net;
    int rc;
    if (!out) return QRT_EARG;
    *out = NULL;
    if (err && errlen) err[0] = 0;
    if (!dir || !pack) return efail(err, errlen, QRT_EARG, "dir and pack are required");
    snprintf(path, sizeof path, "%s/%s", dir, NET_META);
    f = fopen(path, "rb");
    if (!f) return efail(err, errlen, QRT_ESYS, "cannot open %s: %s", path, strerror(errno));
    net = calloc(1, sizeof *net);
    if (!net) {
        fclose(f);
        return efail(err, errlen, QRT_ENOMEM, "malloc failed");
    }
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    net->text = malloc(sz > 0 ? (size_t)sz + 1 : 1);
    if (!net->text || sz < 0 || fread(net->text, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        qrt_net_free(net);
        return efail(err, errlen, QRT_ESYS, "cannot read %s", path);
    }
    fclose(f);
    net->text[sz] = 0;
    {
        char *r = net->text, *w = net->text;
        for (; r < net->text + sz; r++) {
            if (*r == '\r') {
                *w++ = '\n';
                if (r + 1 < net->text + sz && r[1] == '\n') r++;
            } else {
                *w++ = *r;
            }
        }
        *w = 0;
    }
    net->pack = pack;
    rc = parse_text(net, err, errlen);
    if (!rc) rc = check_net(net, err, errlen);
    if (rc) {
        qrt_net_free(net);
        return rc;
    }
    *out = net;
    return 0;
}

void qrt_net_free(qrt_net *net)
{
    int k;
    if (!net) return;
    for (k = 0; k < net->n_steps; k++) {
        free((void *)net->steps[k].bkey);
        free((void *)net->steps[k].bval);
        free(net->steps[k].obj);
    }
    free(net->steps);
    free(net->objs);
    free(net->text);
    free(net);
}

int qrt_net_info_get(const qrt_net *net, qrt_net_info *out)
{
    int k;
    if (!net || !out) return QRT_EARG;
    memset(out, 0, sizeof *out);
    out->arena_bytes = net->arena;
    out->weights_bytes = net->weights;
    out->n_steps = net->n_steps;
    for (k = 0; k < net->n_steps; k++) {
        if (net->steps[k].kind == QRT_STEP_CALL) out->n_call++;
        else out->n_glue[net->steps[k].kind - 1]++;
    }
    out->in_c = net->in_c, out->in_h = net->in_h, out->in_w = net->in_w;
    out->out_c = net->out_c, out->out_h = net->out_h, out->out_w = net->out_w;
    return 0;
}

static float clip06(float v)
{
    float r;
    if (v != v) return v;
    r = v > 0.0f ? v : 0.0f;
    return r < 6.0f ? r : 6.0f;
}

int qrt_net_glue_host(const qrt_net_glue_args *g, float *dst, const float *src, const float *src2)
{
    int32_t ch, y, x, i, h2, w2;
    if (!g || !dst || !src) return QRT_EARG;
    h2 = g->h + 2;
    w2 = g->w + 2;
    switch (g->kind) {
    case QRT_GLUE_BIAS_FILL:
        for (y = 0; y < g->rows; y++)
            for (x = 0; x < g->cols; x++) dst[(size_t)y * g->cols + x] = src[y];
        return 0;
    case QRT_GLUE_TO_REC:
        for (ch = 0; ch < g->c; ch++)
            for (y = 0; y < h2; y++)
                for (x = 0; x < w2; x++) {
                    float v = 0.0f;
                    if (y > 0 && y <= g->h && x > 0 && x <= g->w) {
                        v = src[(size_t)ch * g->cstride + (size_t)(y - 1) * g->w + (x - 1)];
                        if (g->clip) v = clip06(v);
                    }
                    dst[((size_t)ch * h2 + y) * w2 + x] = v;
                }
        return 0;
    case QRT_GLUE_TO_BLK:
        for (ch = 0; ch < g->c; ch++)
            for (y = 0; y < h2; y++)
                for (x = 0; x < w2; x++) {
                    float v = 0.0f;
                    if (y > 0 && y <= g->h && x > 0 && x <= g->w) {
                        v = src[(size_t)ch * g->cstride + (size_t)(y - 1) * g->w + (x - 1)];
                        if (g->clip) v = clip06(v);
                    }
                    dst[(((size_t)(ch / 16) * h2 + y) * w2 + x) * 16 + (ch % 16)] = v;
                }
        return 0;
    case QRT_GLUE_FROM_BLK:
        for (ch = 0; ch < g->c; ch++)
            for (y = 0; y < g->h; y++)
                for (x = 0; x < g->w; x++)
                    dst[((size_t)ch * g->h + y) * g->w + x] = src[(((size_t)(ch / 16) * g->h + y) * g->w + x) * 16 + (ch % 16)];
        return 0;
    case QRT_GLUE_COPY:
        for (ch = 0; ch < g->c; ch++)
            for (i = 0; i < g->p; i++) {
                float v = src[(size_t)ch * g->cstride + i];
                dst[(size_t)ch * g->p + i] = g->clip ? clip06(v) : v;
            }
        return 0;
    case QRT_GLUE_ADD:
        if (!src2) return QRT_EARG;
        for (ch = 0; ch < g->c; ch++)
            for (i = 0; i < g->p; i++) dst[(size_t)ch * g->p + i] = src[(size_t)ch * g->cstride + i] + src2[(size_t)ch * g->cstride_b + i];
        return 0;
    default:
        return QRT_EARG;
    }
}

int qrt_net_open(qrt_rt *rt, const qrt_net *net, const void *weights, size_t weights_bytes, qrt_net_inst **out, char *err, size_t errlen)
{
    qrt_net_inst *inst;
    size_t mark;
    int rc;
    if (!out) return QRT_EARG;
    *out = NULL;
    if (err && errlen) err[0] = 0;
    if (!rt || !net || (!weights && weights_bytes)) return efail(err, errlen, QRT_EARG, "rt, net and weights are required");
    if (weights_bytes != net->weights) return efail(err, errlen, QRT_EARG, "weights are %zu bytes, but net.meta says %u bytes", weights_bytes, net->weights);
    inst = calloc(1, sizeof *inst);
    if (!inst) return efail(err, errlen, QRT_ENOMEM, "malloc failed");
    mark = qrt_mark(rt);
    rc = qrt_alloc(rt, net->arena, &inst->arena);
    if (!rc) rc = qrt_alloc(rt, net->weights ? net->weights : 1, &inst->weights);
    if (rc) {
        efail(err, errlen, rc, "arena (%u bytes) + weights (%u bytes) do not fit in the data region: %s", net->arena, net->weights, qrt_errmsg(rt));
        qrt_release(rt, mark);
        free(inst);
        return rc;
    }
    if (net->weights) memcpy(inst->weights.host, weights, net->weights);
    memset(inst->arena.host, 0, net->arena);
    inst->rt = rt;
    inst->net = net;
    inst->drain_mode = QRT_NET_DRAIN_ONCE;
    inst->drained = 0;
    *out = inst;
    return 0;
}

static int inst_fail(qrt_net_inst *inst, int rc, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(inst->err, sizeof inst->err, fmt, ap);
    va_end(ap);
    return rc;
}

int qrt_net_set_drain(qrt_net_inst *inst, int mode)
{
    if (!inst) return QRT_EARG;
    if (mode != QRT_NET_DRAIN_ONCE && mode != QRT_NET_DRAIN_EVERY) return inst_fail(inst, QRT_EARG, "drain mode %d must be 0 (once) or 1 (every)", mode);
    inst->drain_mode = mode;
    return 0;
}

static qrt_buf obj_buf(const qrt_net_inst *inst, int o)
{
    const net_obj *ob = &inst->net->objs[o];
    const qrt_buf *base = ob->is_const ? &inst->weights : &inst->arena;
    qrt_buf b;
    b.host = (uint8_t *)base->host + ob->off;
    b.bus = base->bus + ob->off;
    b.size = ob->bytes;
    return b;
}

int qrt_net_step(qrt_net_inst *inst, int k, qrt_net_stats *stats)
{
    const net_step *s;
    double t0;
    int rc;
    if (!inst) return QRT_EARG;
    if (inst->failed) return inst_fail(inst, QRT_EBROKEN, "the net is unusable after an earlier call failure (close and reopen it)");
    if (k < 0 || k >= inst->net->n_steps) return inst_fail(inst, QRT_EARG, "step index %d is out of range (%d steps)", k, inst->net->n_steps);
    s = &inst->net->steps[k];
    t0 = now_ms();
    if (s->kind == QRT_STEP_CALL) {
        qrt_buf *bufs = calloc((size_t)s->nptr + 1, sizeof *bufs);
        qrt_stats st;
        qrt_call_info ci;
        int j, skip;
        if (!bufs) return inst_fail(inst, QRT_ENOMEM, "malloc failed");
        for (j = 0; j < s->nptr; j++) bufs[j] = obj_buf(inst, s->obj[j]);
        skip = inst->drain_mode == QRT_NET_DRAIN_ONCE && inst->drained;
        qrt_pack_call(inst->net->pack, s->call, &ci);
        rc = qrt_call_ex(inst->rt, s->call, bufs, s->nptr, &st, skip);
        free(bufs);
        if (!rc && ci.drain && !skip) inst->drained = 1;
        if (stats) {
            stats->call_ms += now_ms() - t0;
            stats->drain_ms += st.drain_ms;
            stats->exec_ms += st.exec_ms;
            stats->wait_ms += st.wait_ms;
            stats->n_call++;
        }
        if (rc) {
            inst->failed = 1;
            return inst_fail(inst, rc, "step %d (call %s) failed: %s", k, s->name, qrt_errmsg(inst->rt));
        }
    } else {
        qrt_buf d = obj_buf(inst, s->dst_o), a = d, b = d;
        if (s->kind == QRT_GLUE_BIAS_FILL) a = obj_buf(inst, s->bias_o);
        else if (s->kind == QRT_GLUE_ADD) a = obj_buf(inst, s->a_o), b = obj_buf(inst, s->b_o);
        else a = obj_buf(inst, s->src_o);
        rc = qrt_net_glue_host(&s->g, (float *)d.host, (const float *)a.host, s->kind == QRT_GLUE_ADD ? (const float *)b.host : NULL);
        if (rc) return inst_fail(inst, rc, "step %d: unknown glue kind %d", k, s->kind);
        if (stats) {
            stats->glue_ms[s->kind - 1] += now_ms() - t0;
            stats->glue_n[s->kind - 1]++;
        }
    }
    if (stats) stats->n_steps++;
    return 0;
}

int qrt_net_put_input(qrt_net_inst *inst, const void *in, size_t in_bytes)
{
    const qrt_net *net;
    size_t need_in;
    qrt_buf b;
    if (!inst) return QRT_EARG;
    net = inst->net;
    need_in = (size_t)net->in_c * net->in_h * net->in_w * 4;
    if (!in || in_bytes != need_in) return inst_fail(inst, QRT_EARG, "input is %zu bytes, expected %u x %u x %u x 4 = %zu bytes", in_bytes, net->in_c, net->in_h, net->in_w, need_in);
    b = obj_buf(inst, net->in_o);
    if (!net->in_rec) {
        memcpy(b.host, in, need_in);
    } else {
        const float *src = (const float *)in;
        float *dst = (float *)b.host;
        size_t h = net->in_h, w = net->in_w, w2 = w + 2, plane = (h + 2) * w2, used = (size_t)net->in_c * plane;
        uint32_t ch, y;
        for (ch = 0; ch < net->in_c; ch++) {
            float *pl = dst + ch * plane;
            memset(pl, 0, w2 * sizeof(float));
            for (y = 0; y < h; y++) {
                float *row = pl + (y + 1) * w2;
                row[0] = 0.0f;
                memcpy(row + 1, src + ((size_t)ch * h + y) * w, w * sizeof(float));
                row[w + 1] = 0.0f;
            }
            memset(pl + (h + 1) * w2, 0, w2 * sizeof(float));
        }
        memset(dst + used, 0, net->objs[net->in_o].bytes - used * sizeof(float));
    }
    return 0;
}

int qrt_net_run_steps(qrt_net_inst *inst, const void *in, size_t in_bytes, void *out, size_t out_bytes, qrt_net_stats *stats, qrt_net_step_time *steps,
                      int nsteps)
{
    const qrt_net *net;
    qrt_net_stats local;
    size_t need_in, need_out;
    double t0, t1;
    qrt_buf b;
    int k, g, rc;
    if (!inst) return QRT_EARG;
    net = inst->net;
    if (!stats) stats = &local;
    memset(stats, 0, sizeof *stats);
    if (inst->failed) return inst_fail(inst, QRT_EBROKEN, "the net is unusable after an earlier call failure (close and reopen it)");
    if (steps && nsteps != net->n_steps) return inst_fail(inst, QRT_EARG, "steps has %d elements, but the net has %d steps", nsteps, net->n_steps);
    need_in = (size_t)net->in_c * net->in_h * net->in_w * 4;
    need_out = (size_t)net->out_c * net->out_h * net->out_w * 4;
    if (!in || in_bytes != need_in) return inst_fail(inst, QRT_EARG, "input is %zu bytes, expected %u x %u x %u x 4 = %zu bytes", in_bytes, net->in_c, net->in_h, net->in_w, need_in);
    if (!out || out_bytes != need_out)
        return inst_fail(inst, QRT_EARG, "output is %zu bytes, expected %u x %u x %u x 4 = %zu bytes", out_bytes, net->out_c, net->out_h, net->out_w, need_out);
    inst->drained = 0;
    t0 = now_ms();
    rc = qrt_net_put_input(inst, in, in_bytes);
    if (rc) return rc;
    stats->in_ms = now_ms() - t0;
    for (k = 0; k < net->n_steps; k++) {
        qrt_net_stats before = *stats;
        double ts = now_ms();
        rc = qrt_net_step(inst, k, stats);
        if (steps) {
            qrt_net_step_time *st = &steps[k];
            st->ms = now_ms() - ts;
            st->call_ms = stats->call_ms - before.call_ms;
            st->drain_ms = stats->drain_ms - before.drain_ms;
            st->exec_ms = stats->exec_ms - before.exec_ms;
            st->wait_ms = stats->wait_ms - before.wait_ms;
            st->glue_ms = 0;
            for (g = 0; g < QRT_NET_NGLUE; g++) st->glue_ms += stats->glue_ms[g] - before.glue_ms[g];
        }
        if (rc) {
            stats->total_ms = now_ms() - t0;
            return rc;
        }
    }
    t1 = now_ms();
    b = obj_buf(inst, net->out_o);
    memcpy(out, b.host, need_out);
    stats->out_ms = now_ms() - t1;
    stats->total_ms = now_ms() - t0;
    return 0;
}

int qrt_net_run(qrt_net_inst *inst, const void *in, size_t in_bytes, void *out, size_t out_bytes, qrt_net_stats *stats)
{
    return qrt_net_run_steps(inst, in, in_bytes, out, out_bytes, stats, NULL, 0);
}

int qrt_net_step_info(const qrt_net *net, int k, const char **name, int *kind)
{
    const net_step *s;
    if (!net || k < 0 || k >= net->n_steps) return QRT_EARG;
    s = &net->steps[k];
    if (name) *name = s->kind == QRT_STEP_CALL ? s->name : GLUE_NAMES[s->kind - 1];
    if (kind) *kind = s->kind;
    return 0;
}

int qrt_net_blob(const qrt_net_inst *inst, const char *name, qrt_buf *out)
{
    int o;
    if (!inst || !name || !out) return QRT_EARG;
    o = find_obj(inst->net, name);
    if (o < 0) return QRT_EARG;
    *out = obj_buf(inst, o);
    return 0;
}

int qrt_net_arena(const qrt_net_inst *inst, qrt_buf *out)
{
    if (!inst || !out) return QRT_EARG;
    *out = inst->arena;
    return 0;
}

const char *qrt_net_errmsg(const qrt_net_inst *inst)
{
    return inst ? inst->err : "";
}

void qrt_net_close(qrt_net_inst *inst)
{
    free(inst);
}
