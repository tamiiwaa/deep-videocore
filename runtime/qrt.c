#include "qrt.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define META_NAME "pack.meta"
#define FORMAT_VERSION 1
#define MSG_BYTES 1024
#define REPR_BYTES 384
#define POLL_NS 10000L

typedef struct {
    const char *name;
    // QRT_KIND_*
    int kind;
    // QRT_DTYPE_*
    int dtype;
} kparam;

typedef struct {
    // kid
    const char *kid;
    const char *version;
    const char *source;
    const char *code_file;
    const char *sha256;
    uint32_t words;
    uint8_t *code;
    int n_params;
    kparam *params;
    int n_builds;
    int64_t (*builds)[7];
} kernel_rec;

typedef struct {
    const char *name;
    // QRT_KIND_*
    int kind;
    // QRT_DTYPE_*
    int dtype;
    uint32_t count;
    // QRT_ROLE_*
    int role;
    uint32_t bits;
} arg_rec;

typedef struct {
    int ln;
    int ntok;
    char **tok;
} mline;

typedef struct {
    const char *name;
    const char *kid;
    int kernel;
    uint32_t n_qpu;
    uint32_t timeout_ms;
    const char *done_param;
    int drain;
    int n_args;
    arg_rec *args;
    int n_ptr;
    int done_arg;
    mline **arg_lines;
    int n_arg_lines;
} call_rec;

struct qrt_pack {
    char *text;
    mline *lines;
    int n_lines;
    char **toks;
    kernel_rec *kernels;
    int n_kernels;
    call_rec *calls;
    int n_calls;
    const char *drain_code_file;
    const char *drain_sha;
    uint32_t drain_words;
    uint8_t *drain_code;
    uint32_t drain_magic;
    int has_drain;
    char *dir;
};

typedef struct {
    char *buf;
    size_t n;
} errout;

static int fail(errout *e, int code, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static int fail(errout *e, int code, const char *fmt, ...)
{
    va_list ap;
    if (e->buf && e->n) {
        va_start(ap, fmt);
        vsnprintf(e->buf, e->n, fmt, ap);
        va_end(ap);
    }
    return code;
}

static void py_repr(const char *s, char *out, size_t n)
{
    char q = (strchr(s, '\'') && !strchr(s, '"')) ? '"' : '\'';
    size_t k = 0;
    const unsigned char *p = (const unsigned char *)s;
    char tmp[8];
    if (n < 3) {
        if (n) out[0] = 0;
        return;
    }
    out[k++] = q;
    for (; *p; p++) {
        const char *add = NULL;
        size_t len;
        if (*p == '\\') add = "\\\\";
        else if (*p == '\n') add = "\\n";
        else if (*p == '\r') add = "\\r";
        else if (*p == '\t') add = "\\t";
        else if (*p == (unsigned char)q) add = q == '\'' ? "\\'" : "\\\"";
        else if (*p < 0x20 || *p == 0x7f) {
            snprintf(tmp, sizeof tmp, "\\x%02x", *p);
            add = tmp;
        }
        if (add) {
            len = strlen(add);
            if (k + len + 2 > n) break;
            memcpy(out + k, add, len);
            k += len;
        } else {
            if (k + 3 > n) break;
            out[k++] = (char)*p;
        }
    }
    out[k++] = q;
    out[k] = 0;
}

static void py_list(char *const *tok, int ntok, char *out, size_t n)
{
    char r[REPR_BYTES];
    size_t k = 0;
    int i;
    if (n < 3) {
        if (n) out[0] = 0;
        return;
    }
    out[k++] = '[';
    for (i = 0; i < ntok; i++) {
        size_t len;
        py_repr(tok[i], r, sizeof r);
        len = strlen(r);
        if (k + len + (i ? 2 : 0) + 2 > n) break;
        if (i) {
            out[k++] = ',';
            out[k++] = ' ';
        }
        memcpy(out + k, r, len);
        k += len;
    }
    out[k++] = ']';
    out[k] = 0;
}

static void join_tok(char *const *tok, int ntok, char *out, size_t n)
{
    size_t k = 0;
    int i;
    if (!n) return;
    out[0] = 0;
    for (i = 0; i < ntok; i++) {
        size_t len = strlen(tok[i]);
        if (k + len + 2 > n) break;
        if (i) out[k++] = ' ';
        memcpy(out + k, tok[i], len);
        k += len;
        out[k] = 0;
    }
}

static size_t cp_len(const char *s)
{
    size_t n = 0;
    for (; *s; s++)
        if (((unsigned char)*s & 0xc0) != 0x80) n++;
    return n;
}

static size_t cp_prefix(const char *s, size_t ncp)
{
    size_t b = 0, c = 0;
    while (s[b]) {
        if (((unsigned char)s[b] & 0xc0) != 0x80) {
            if (c == ncp) break;
            c++;
        }
        b++;
    }
    return b;
}

static int py_space(char c)
{
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || (c >= 0x1c && c <= 0x1f);
}

static int py_digits(const char *s, size_t len, int base, int lead_us, uint64_t *v, int *sat)
{
    size_t i;
    int prev_digit = lead_us, nd = 0;
    *v = 0;
    *sat = 0;
    if (!len) return 0;
    for (i = 0; i < len; i++) {
        int d;
        char c = s[i];
        if (c == '_') {
            if (!prev_digit) return 0;
            prev_digit = 0;
            continue;
        }
        if (c >= '0' && c <= '9') d = c - '0';
        else if (base == 16 && c >= 'a' && c <= 'f') d = c - 'a' + 10;
        else if (base == 16 && c >= 'A' && c <= 'F') d = c - 'A' + 10;
        else return 0;
        if (*v > (UINT64_MAX - (uint64_t)d) / (uint64_t)base) *sat = 1;
        else *v = *v * (uint64_t)base + (uint64_t)d;
        prev_digit = 1;
        nd++;
    }
    return prev_digit && nd > 0;
}

static int py_int(errout *e, const char *tok, const char *what, int has_lo, int64_t lo, int has_hi, int64_t hi, int64_t *out)
{
    const char *s = tok, *t;
    int neg = 0, sat;
    uint64_t u;
    int64_t v;
    char r[REPR_BYTES];
    while (*s && py_space(*s)) s++;
    t = s + strlen(s);
    while (t > s && py_space(t[-1])) t--;
    if (s < t && (*s == '+' || *s == '-')) {
        neg = *s == '-';
        s++;
    }
    if (!py_digits(s, (size_t)(t - s), 10, 0, &u, &sat)) {
        py_repr(tok, r, sizeof r);
        return fail(e, QRT_EFORMAT, "%s is not an integer: %s", what, r);
    }
    if (sat || u > (uint64_t)INT64_MAX) v = neg ? INT64_MIN : INT64_MAX;
    else v = neg ? -(int64_t)u : (int64_t)u;
    if ((has_lo && v < lo) || (has_hi && v > hi)) {
        if (sat || u > (uint64_t)INT64_MAX)
            return fail(e, QRT_EFORMAT, "%s is out of range: %s%.*s", what, neg ? "-" : "", (int)(t - s), s);
        return fail(e, QRT_EFORMAT, "%s is out of range: %lld", what, (long long)v);
    }
    *out = v;
    return 0;
}

static int py_hex32(errout *e, const char *tok, const char *what, uint32_t *out)
{
    char r[REPR_BYTES];
    uint64_t u;
    int sat;
    py_repr(tok, r, sizeof r);
    if (cp_len(tok) != 10 || strncmp(tok, "0x", 2) != 0)
        return fail(e, QRT_EFORMAT, "%s must be 0x followed by 8 hex digits: %s", what, r);
    if (!py_digits(tok + 2, strlen(tok + 2), 16, 1, &u, &sat) || sat || u > 0xffffffffull)
        return fail(e, QRT_EFORMAT, "%s is not hexadecimal: %s", what, r);
    *out = (uint32_t)u;
    return 0;
}

typedef struct {
    mline *head;
    mline *body;
    int nbody;
} mblock;

typedef struct {
    const char *key;
    int multi;
} fieldspec;

typedef struct {
    mline *line[8];
    int cnt[8];
} fields;

static int get_fields(errout *e, const mblock *b, const fieldspec *spec, int nspec, fields *f)
{
    char hj[MSG_BYTES / 2], r[REPR_BYTES];
    int i, j;
    memset(f, 0, sizeof *f);
    join_tok(b->head->tok, b->head->ntok, hj, sizeof hj);
    for (i = 0; i < b->nbody; i++) {
        mline *l = &b->body[i];
        for (j = 0; j < nspec; j++)
            if (!strcmp(l->tok[0], spec[j].key)) break;
        if (j == nspec) {
            py_repr(l->tok[0], r, sizeof r);
            return fail(e, QRT_EFORMAT, "unknown record (line %d): %s (block %s)", l->ln, r, hj);
        }
        if (!spec[j].multi && f->cnt[j])
            return fail(e, QRT_EFORMAT, "duplicate record %s (line %d, block %s)", spec[j].key, l->ln, hj);
        if (!f->cnt[j]) f->line[j] = l;
        f->cnt[j]++;
    }
    return 0;
}

static int need_fields(errout *e, const mblock *b, const fieldspec *spec, int nspec, const fields *f)
{
    char hj[MSG_BYTES / 2];
    int j;
    for (j = 0; j < nspec; j++)
        if (!f->cnt[j]) {
            join_tok(b->head->tok, b->head->ntok, hj, sizeof hj);
            return fail(e, QRT_EFORMAT, "missing record %s (block %s)", spec[j].key, hj);
        }
    return 0;
}

static int one(errout *e, const mblock *b, const mline *l, const char **out)
{
    char hj[MSG_BYTES / 2];
    if (l->ntok != 2) {
        join_tok(b->head->tok, b->head->ntok, hj, sizeof hj);
        return fail(e, QRT_EFORMAT, "record %s takes exactly 1 argument (block %s)", l->tok[0], hj);
    }
    *out = l->tok[1];
    return 0;
}

static int split_lines(errout *e, qrt_pack *p)
{
    char *s = p->text;
    size_t nl = 1, nt = 0, i;
    int ln = 0;
    for (i = 0; s[i]; i++) {
        if (s[i] == '\n' || s[i] == '\r') nl++;
        if (s[i] == ' ') nt++;
    }
    p->lines = calloc(nl, sizeof *p->lines);
    p->toks = calloc(nt + nl, sizeof *p->toks);
    if (!p->lines || !p->toks) return fail(e, QRT_ENOMEM, "out of memory (pack.meta lines)");
    nt = 0;
    while (*s || ln == 0) {
        char *start = s, *end, *a, *b;
        while (*s && *s != '\n' && *s != '\r') s++;
        end = s;
        if (*s == '\r' && s[1] == '\n') {
            *s = 0;
            s += 2;
        } else if (*s) {
            *s = 0;
            s++;
        }
        ln++;
        *end = 0;
        a = start;
        b = end;
        while (a < b && py_space(*a)) a++;
        while (b > a && py_space(b[-1])) b--;
        *b = 0;
        if (a < b && *a != '#') {
            mline *l = &p->lines[p->n_lines++];
            char *q = a;
            l->ln = ln;
            l->tok = &p->toks[nt];
            l->tok[l->ntok++] = q;
            for (; *q; q++)
                if (*q == ' ') {
                    *q = 0;
                    l->tok[l->ntok++] = q + 1;
                }
            nt += (size_t)l->ntok;
        }
        if (!*s) break;
    }
    return 0;
}

static int read_blocks(errout *e, qrt_pack *p, mblock **blocks, int *nblocks)
{
    mblock *bl = calloc((size_t)p->n_lines + 1, sizeof *bl), *cur = NULL;
    char r[REPR_BYTES], hj[MSG_BYTES / 2];
    int i, nb = 0;
    *blocks = bl;
    *nblocks = 0;
    if (!bl) return fail(e, QRT_ENOMEM, "out of memory (blocks)");
    for (i = 0; i < p->n_lines; i++) {
        mline *l = &p->lines[i];
        const char *k = l->tok[0];
        if (!cur) {
            if (!strcmp(k, "kpack") || !strcmp(k, "uniform_prefix")) {
                bl[nb].head = l;
                bl[nb].body = l + 1;
                bl[nb].nbody = 0;
                nb++;
            } else if (!strcmp(k, "kernel") || !strcmp(k, "drain") || !strcmp(k, "call")) {
                cur = &bl[nb];
                cur->head = l;
                cur->body = l + 1;
                cur->nbody = 0;
            } else {
                py_repr(k, r, sizeof r);
                return fail(e, QRT_EFORMAT, "unknown record (line %d): %s", l->ln, r);
            }
        } else if (!strcmp(k, "end")) {
            if (l->ntok != 1) return fail(e, QRT_EFORMAT, "extra token after end (line %d)", l->ln);
            nb++;
            cur = NULL;
        } else {
            cur->nbody++;
        }
    }
    *nblocks = nb;
    if (cur) {
        join_tok(cur->head->tok, cur->head->ntok, hj, sizeof hj);
        return fail(e, QRT_EFORMAT, "block %s is not closed by end", hj);
    }
    return 0;
}

static int check_code(errout *e, const char *dir, const char *fname, int64_t words, const char *sha, const char *what, uint8_t **code)
{
    char r[REPR_BYTES], path[4096];
    const char *c;
    struct stat st;
    FILE *fp;
    long sz;
    uint8_t *buf;
    int ok = cp_len(sha) == 64;
    for (c = sha; ok && *c; c++)
        if (!((*c >= '0' && *c <= '9') || (*c >= 'a' && *c <= 'f'))) ok = 0;
    if (!ok) {
        py_repr(sha, r, sizeof r);
        return fail(e, QRT_EFORMAT, "%s: sha256 must be 64 lowercase hex digits: %s", what, r);
    }
    if (strlen(fname) != 16 + 9 || strncmp(fname, sha, 16) != 0 || strcmp(fname + 16, ".code.bin") != 0)
        return fail(e, QRT_EFORMAT, "%s: code file name %s does not match the first 16 digits of sha256", what, fname);
    snprintf(path, sizeof path, "%s/%s", dir, fname);
    if (stat(path, &st) != 0 || !S_ISREG(st.st_mode))
        return fail(e, QRT_EFORMAT, "%s: .code.bin not found: %s", what, fname);
    fp = fopen(path, "rb");
    if (!fp) return fail(e, QRT_ESYS, "%s: cannot open .code.bin: %s (%s)", what, fname, strerror(errno));
    fseek(fp, 0, SEEK_END);
    sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz < 0 || sz % 8 || (int64_t)(sz / 8) != words) {
        fclose(fp);
        return fail(e, QRT_EFORMAT, "%s: words %lld does not match the .code.bin size of %ld bytes", what, (long long)words, sz);
    }
    buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, fp) != (size_t)sz) {
        fclose(fp);
        free(buf);
        return fail(e, QRT_ESYS, "%s: cannot read .code.bin: %s", what, fname);
    }
    fclose(fp);
    *code = buf;
    return 0;
}

static const fieldspec KERNEL_KEYS[] = {
    {"version", 0}, {"source", 0}, {"build", 1}, {"code", 0}, {"words", 0}, {"sha256", 0}, {"param", 1},
};
static const fieldspec DRAIN_KEYS[] = {
    {"code", 0}, {"words", 0}, {"sha256", 0}, {"uniform", 0}, {"sentinel", 0},
};
static const fieldspec CALL_KEYS[] = {
    {"kernel", 0}, {"n_qpu", 0}, {"timeout_ms", 0}, {"done_param", 0}, {"drain", 0}, {"arg", 1},
};
static const char *const ROLE_NAMES[] = {"in", "out", "inout", "done"};

static int load_kernel(errout *e, qrt_pack *p, const mblock *b)
{
    fields f;
    kernel_rec *k;
    const char *kid, *version = NULL, *sha = NULL, *fname = NULL, *wtok = NULL, *source = NULL;
    char want[MSG_BYTES / 2], what[MSG_BYTES / 2], lst[MSG_BYTES / 2];
    int64_t words, bv[7];
    int i, j, rc, nb;
    size_t s8;
    if (b->head->ntok != 2) return fail(e, QRT_EFORMAT, "kernel takes exactly 1 argument (kid)");
    kid = b->head->tok[1];
    for (i = 0; i < p->n_kernels; i++)
        if (!strcmp(p->kernels[i].kid, kid)) return fail(e, QRT_EFORMAT, "duplicate kernel kid: %s", kid);
    if ((rc = get_fields(e, b, KERNEL_KEYS, 7, &f)) || (rc = need_fields(e, b, KERNEL_KEYS, 7, &f))) return rc;
    if ((rc = one(e, b, f.line[0], &version))) return rc;
    k = &p->kernels[p->n_kernels];
    memset(k, 0, sizeof *k);
    k->kid = kid;
    k->version = version;
    k->builds = calloc((size_t)f.cnt[2], sizeof *k->builds);
    k->params = calloc((size_t)f.cnt[6], sizeof *k->params);
    if (!k->builds || !k->params) {
        free(k->builds);
        free(k->params);
        return fail(e, QRT_ENOMEM, "out of memory (kernel)");
    }
    p->n_kernels++;
    nb = 0;
    for (i = 0; i < b->nbody; i++) {
        const mline *l = &b->body[i];
        if (strcmp(l->tok[0], "build")) continue;
        if (l->ntok == 2 && !strcmp(l->tok[1], "-")) continue;
        if (l->ntok - 1 != 7) {
            py_list(l->tok + 1, l->ntok - 1, lst, sizeof lst);
            return fail(e, QRT_EFORMAT, "kernel %s: build must be 7 integers or `-`: %s", kid, lst);
        }
        for (j = 0; j < 7; j++)
            if ((rc = py_int(e, l->tok[1 + j], "build", 1, 0, 0, 0, &bv[j]))) return rc;
        for (j = 0; j < nb; j++)
            if (!memcmp(k->builds[j], bv, sizeof bv)) break;
        if (j == nb) memcpy(k->builds[nb++], bv, sizeof bv);
    }
    k->n_builds = nb;
    if ((rc = one(e, b, f.line[5], &sha))) return rc;
    s8 = cp_prefix(sha, 8);
    snprintf(want, sizeof want, "%s-%.*s", version, (int)s8, sha);
    if (strcmp(kid, want))
        return fail(e, QRT_EFORMAT, "kernel %s: kid does not match version and the first 8 digits of sha256 (%s)", kid, want);
    if ((rc = one(e, b, f.line[3], &fname))) return rc;
    if ((rc = one(e, b, f.line[4], &wtok))) return rc;
    if ((rc = py_int(e, wtok, "words", 1, 1, 0, 0, &words))) return rc;
    snprintf(what, sizeof what, "kernel %s", kid);
    if ((rc = check_code(e, p->dir, fname, words, sha, what, &k->code))) return rc;
    k->code_file = fname;
    k->sha256 = sha;
    k->words = (uint32_t)words;
    for (i = 0; i < b->nbody; i++) {
        const mline *l = &b->body[i];
        kparam *q;
        if (strcmp(l->tok[0], "param")) continue;
        q = &k->params[k->n_params];
        if (l->ntok == 4 && !strcmp(l->tok[2], "ptr") && (!strcmp(l->tok[3], "float32") || !strcmp(l->tok[3], "int32"))) {
            q->kind = QRT_KIND_PTR;
            q->dtype = !strcmp(l->tok[3], "int32") ? QRT_DTYPE_INT32 : QRT_DTYPE_FLOAT32;
        } else if (l->ntok == 3 && (!strcmp(l->tok[2], "int") || !strcmp(l->tok[2], "float"))) {
            q->kind = !strcmp(l->tok[2], "int") ? QRT_KIND_INT : QRT_KIND_FLOAT;
        } else {
            py_list(l->tok + 1, l->ntok - 1, lst, sizeof lst);
            return fail(e, QRT_EFORMAT, "kernel %s: bad param format: %s", kid, lst);
        }
        q->name = l->tok[1];
        k->n_params++;
    }
    for (i = 0; i < k->n_params; i++)
        for (j = 0; j < i; j++)
            if (!strcmp(k->params[i].name, k->params[j].name)) {
                char *names[64];
                int n = k->n_params < 64 ? k->n_params : 64, t;
                for (t = 0; t < n; t++) names[t] = (char *)k->params[t].name;
                py_list(names, n, lst, sizeof lst);
                return fail(e, QRT_EFORMAT, "kernel %s: duplicate param name: %s", kid, lst);
            }
    if ((rc = one(e, b, f.line[1], &source))) return rc;
    k->source = source;
    return 0;
}

static int load_drain(errout *e, qrt_pack *p, const mblock *b)
{
    fields f;
    const mline *u, *s;
    const char *fname = NULL, *wtok = NULL, *sha = NULL;
    char lst[MSG_BYTES / 2];
    int64_t words;
    int rc;
    if (b->head->ntok != 1) return fail(e, QRT_EFORMAT, "drain takes no arguments");
    if (p->has_drain) return fail(e, QRT_EFORMAT, "duplicate drain");
    if ((rc = get_fields(e, b, DRAIN_KEYS, 5, &f)) || (rc = need_fields(e, b, DRAIN_KEYS, 5, &f))) return rc;
    u = f.line[3];
    if (u->ntok != 2 || strcmp(u->tok[1], "sentinel_ptr")) {
        py_list(u->tok + 1, u->ntok - 1, lst, sizeof lst);
        return fail(e, QRT_EFORMAT, "drain uniform must be only `sentinel_ptr`: %s", lst);
    }
    s = f.line[4];
    if (s->ntok != 5 || strcmp(s->tok[1], "int32") || strcmp(s->tok[2], "16") || strcmp(s->tok[4], "lane")) {
        py_list(s->tok + 1, s->ntok - 1, lst, sizeof lst);
        return fail(e, QRT_EFORMAT, "drain sentinel must be `int32 16 0x<value> lane`: %s", lst);
    }
    if ((rc = one(e, b, f.line[0], &fname))) return rc;
    if ((rc = one(e, b, f.line[1], &wtok))) return rc;
    if ((rc = py_int(e, wtok, "words", 1, 1, 0, 0, &words))) return rc;
    if ((rc = one(e, b, f.line[2], &sha))) return rc;
    if ((rc = check_code(e, p->dir, fname, words, sha, "drain", &p->drain_code))) return rc;
    p->drain_code_file = fname;
    p->drain_sha = sha;
    p->drain_words = (uint32_t)words;
    p->has_drain = 1;
    return py_hex32(e, s->tok[3], "sentinel value", &p->drain_magic);
}

static int load_call(errout *e, qrt_pack *p, const mblock *b)
{
    fields f;
    call_rec *c;
    const char *name, *dr = NULL, *tok = NULL;
    char r[REPR_BYTES];
    int64_t v;
    int i, rc, n;
    if (b->head->ntok != 2) return fail(e, QRT_EFORMAT, "call takes exactly 1 argument (the layer name)");
    name = b->head->tok[1];
    for (i = 0; i < p->n_calls; i++)
        if (!strcmp(p->calls[i].name, name)) return fail(e, QRT_EFORMAT, "duplicate call layer name: %s", name);
    if ((rc = get_fields(e, b, CALL_KEYS, 6, &f)) || (rc = need_fields(e, b, CALL_KEYS, 6, &f))) return rc;
    c = &p->calls[p->n_calls];
    memset(c, 0, sizeof *c);
    c->name = name;
    if ((rc = one(e, b, f.line[0], &c->kid))) return rc;
    if ((rc = one(e, b, f.line[1], &tok)) || (rc = py_int(e, tok, "n_qpu", 1, 1, 1, QRT_MAX_QPU, &v))) return rc;
    c->n_qpu = (uint32_t)v;
    if ((rc = one(e, b, f.line[4], &dr))) return rc;
    if (strcmp(dr, "yes") && strcmp(dr, "no")) {
        py_repr(dr, r, sizeof r);
        return fail(e, QRT_EFORMAT, "call %s: drain must be yes or no: %s", name, r);
    }
    c->drain = !strcmp(dr, "yes");
    if ((rc = one(e, b, f.line[2], &tok)) || (rc = py_int(e, tok, "timeout_ms", 1, 1, 0, 0, &v))) return rc;
    c->timeout_ms = v > (int64_t)UINT32_MAX ? UINT32_MAX : (uint32_t)v;
    if ((rc = one(e, b, f.line[3], &c->done_param))) return rc;
    c->arg_lines = calloc((size_t)f.cnt[5], sizeof *c->arg_lines);
    if (!c->arg_lines) return fail(e, QRT_ENOMEM, "out of memory (call)");
    p->n_calls++;
    n = 0;
    for (i = 0; i < b->nbody; i++)
        if (!strcmp(b->body[i].tok[0], "arg")) c->arg_lines[n++] = &b->body[i];
    c->n_arg_lines = n;
    return 0;
}

static int parse_args(errout *e, qrt_pack *p, call_rec *c)
{
    const kernel_rec *k = &p->kernels[c->kernel];
    char lst[MSG_BYTES / 2], r[REPR_BYTES];
    int i, ndone = 0, rc;
    if (c->n_arg_lines != k->n_params)
        return fail(e, QRT_EFORMAT, "call %s: arg count %d differs from the kernel's param count %d", c->name, c->n_arg_lines, k->n_params);
    c->args = calloc((size_t)k->n_params + 1, sizeof *c->args);
    if (!c->args) return fail(e, QRT_ENOMEM, "out of memory (arg)");
    for (i = 0; i < k->n_params; i++) {
        const mline *l = c->arg_lines[i];
        char *const *t = l->tok + 1;
        int nt = l->ntok - 1;
        const kparam *q = &k->params[i];
        const char *want = q->kind == QRT_KIND_PTR ? "ptr" : q->kind == QRT_KIND_INT ? "int" : "float";
        const char *dts = q->dtype == QRT_DTYPE_INT32 ? "int32" : "float32";
        arg_rec *a = &c->args[i];
        int64_t v;
        if (nt < 2 || strcmp(t[0], q->name)) {
            py_list(t, nt < 1 ? nt : 1, lst, sizeof lst);
            return fail(e, QRT_EFORMAT, "call %s: arg %s does not match kernel param %s in name or order", c->name, lst, q->name);
        }
        if (strcmp(t[1], want))
            return fail(e, QRT_EFORMAT, "call %s: arg %s kind %s differs from the param kind %s", c->name, q->name, t[1], want);
        a->name = q->name;
        a->kind = q->kind;
        if (q->kind == QRT_KIND_PTR) {
            int role;
            if (nt != 5 || strcmp(t[2], dts)) {
                py_list(t, nt, lst, sizeof lst);
                return fail(e, QRT_EFORMAT, "call %s: arg %s format or dtype differs from param ptr:%s: %s", c->name, q->name, dts, lst);
            }
            for (role = 0; role < 4; role++)
                if (!strcmp(t[4], ROLE_NAMES[role])) break;
            if (role == 4) {
                py_repr(t[4], r, sizeof r);
                return fail(e, QRT_EFORMAT, "call %s: arg %s role %s must be one of ('in', 'out', 'inout', 'done')", c->name, q->name, r);
            }
            if ((rc = py_int(e, t[3], "ptr count", 1, 1, 0, 0, &v))) return rc;
            if (v > (int64_t)UINT32_MAX) return fail(e, QRT_EFORMAT, "ptr count is out of range: %lld", (long long)v);
            a->dtype = q->dtype;
            a->count = (uint32_t)v;
            a->role = role + 1;
            if (a->role == QRT_ROLE_DONE) {
                ndone++;
                c->done_arg = i;
            }
            c->n_ptr++;
        } else if (q->kind == QRT_KIND_INT) {
            if (nt != 3) return fail(e, QRT_EFORMAT, "call %s: arg %s int takes exactly 1 value", c->name, q->name);
            if ((rc = py_int(e, t[2], "int value", 1, INT32_MIN, 1, INT32_MAX, &v))) return rc;
            a->bits = (uint32_t)(int32_t)v;
        } else {
            if (nt != 3) return fail(e, QRT_EFORMAT, "call %s: arg %s float takes exactly 1 value", c->name, q->name);
            if ((rc = py_hex32(e, t[2], "float value", &a->bits))) return rc;
        }
    }
    c->n_args = k->n_params;
    if (ndone != 1 || strcmp(c->args[c->done_arg].name, c->done_param))
        return fail(e, QRT_EFORMAT, "call %s: there must be exactly 1 arg with role done, and it must have the same name as done_param %s", c->name, c->done_param);
    {
        const arg_rec *d = &c->args[c->done_arg];
        if (d->dtype != QRT_DTYPE_INT32 || (uint64_t)d->count != (uint64_t)c->n_qpu * 16)
            return fail(e, QRT_EFORMAT,
                        "call %s: done must be int32 with n_qpu*16 words: {'name': '%s', 'kind': 'ptr', 'dtype': '%s', 'count': %u, 'role': 'done'}",
                        c->name, d->name, d->dtype == QRT_DTYPE_INT32 ? "int32" : "float32", d->count);
    }
    return 0;
}

static int cmp_kernel(const void *a, const void *b)
{
    return strcmp(((const kernel_rec *)a)->kid, ((const kernel_rec *)b)->kid);
}

int qrt_pack_load(const char *dir, qrt_pack **out, char *err, size_t errlen)
{
    errout e = {err, errlen};
    qrt_pack *p;
    mblock *bl = NULL;
    char path[4096];
    FILE *fp;
    long sz;
    int nb = 0, i, rc = 0, kc = 0, cc = 0;
    int64_t ver;
    if (err && errlen) err[0] = 0;
    if (!out || !dir) return fail(&e, QRT_EARG, "argument is NULL");
    *out = NULL;
    p = calloc(1, sizeof *p);
    if (!p) return fail(&e, QRT_ENOMEM, "out of memory (pack)");
    p->dir = strdup(dir);
    snprintf(path, sizeof path, "%s/%s", dir, META_NAME);
    fp = fopen(path, "rb");
    if (!p->dir || !fp) {
        rc = fail(&e, QRT_ESYS, "cannot open %s: %s (%s)", META_NAME, path, strerror(errno));
        if (fp) fclose(fp);
        goto done;
    }
    fseek(fp, 0, SEEK_END);
    sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    p->text = malloc(sz > 0 ? (size_t)sz + 1 : 1);
    if (!p->text || (sz > 0 && fread(p->text, 1, (size_t)sz, fp) != (size_t)sz)) {
        fclose(fp);
        rc = fail(&e, QRT_ESYS, "cannot read %s", path);
        goto done;
    }
    fclose(fp);
    p->text[sz > 0 ? sz : 0] = 0;
    if (sz > 0 && strlen(p->text) != (size_t)sz) {
        rc = fail(&e, QRT_EFORMAT, "%s contains a NUL byte", META_NAME);
        goto done;
    }
    if ((rc = split_lines(&e, p)) || (rc = read_blocks(&e, p, &bl, &nb))) goto done;
    if (nb == 0 || strcmp(bl[0].head->tok[0], "kpack") || bl[0].head->ntok != 2) {
        rc = fail(&e, QRT_EFORMAT, "the first line must be `kpack <version>`");
        goto done;
    }
    if ((rc = py_int(&e, bl[0].head->tok[1], "kpack version", 0, 0, 0, 0, &ver))) goto done;
    if (ver != FORMAT_VERSION) {
        rc = fail(&e, QRT_EFORMAT, "kpack version %s is not supported (supported: %d)", bl[0].head->tok[1], FORMAT_VERSION);
        goto done;
    }
    if (nb < 2 || bl[1].head->ntok != 3 || strcmp(bl[1].head->tok[0], "uniform_prefix") || strcmp(bl[1].head->tok[1], "qid") ||
        strcmp(bl[1].head->tok[2], "nq")) {
        rc = fail(&e, QRT_EFORMAT, "the second line must be `uniform_prefix qid nq`");
        goto done;
    }
    for (i = 2; i < nb; i++) {
        const char *k = bl[i].head->tok[0];
        if (!strcmp(k, "kernel")) kc++;
        else if (!strcmp(k, "call")) cc++;
    }
    p->kernels = calloc((size_t)kc + 1, sizeof *p->kernels);
    p->calls = calloc((size_t)cc + 1, sizeof *p->calls);
    if (!p->kernels || !p->calls) {
        rc = fail(&e, QRT_ENOMEM, "out of memory (kernel, call)");
        goto done;
    }
    for (i = 2; i < nb; i++) {
        const char *k = bl[i].head->tok[0];
        if (!strcmp(k, "kpack") || !strcmp(k, "uniform_prefix")) rc = fail(&e, QRT_EFORMAT, "duplicate record %s", k);
        else if (!strcmp(k, "kernel")) rc = load_kernel(&e, p, &bl[i]);
        else if (!strcmp(k, "drain")) rc = load_drain(&e, p, &bl[i]);
        else rc = load_call(&e, p, &bl[i]);
        if (rc) goto done;
    }
    if (!p->has_drain) {
        rc = fail(&e, QRT_EFORMAT, "missing drain block");
        goto done;
    }
    qsort(p->kernels, (size_t)p->n_kernels, sizeof *p->kernels, cmp_kernel);
    for (i = 0; i < p->n_calls; i++) {
        call_rec *c = &p->calls[i];
        c->kernel = qrt_pack_find_kernel(p, c->kid);
        if (c->kernel < 0) {
            rc = fail(&e, QRT_EFORMAT, "call %s: refers to an unknown kernel: %s", c->name, c->kid);
            goto done;
        }
        if ((rc = parse_args(&e, p, c))) goto done;
    }
done:
    free(bl);
    if (rc) {
        qrt_pack_free(p);
        return rc;
    }
    for (i = 0; i < p->n_calls; i++) {
        free(p->calls[i].arg_lines);
        p->calls[i].arg_lines = NULL;
    }
    *out = p;
    return 0;
}

void qrt_pack_free(qrt_pack *pack)
{
    int i;
    if (!pack) return;
    for (i = 0; i < pack->n_kernels; i++) {
        free(pack->kernels[i].code);
        free(pack->kernels[i].params);
        free(pack->kernels[i].builds);
    }
    for (i = 0; i < pack->n_calls; i++) {
        free(pack->calls[i].args);
        free(pack->calls[i].arg_lines);
    }
    free(pack->kernels);
    free(pack->calls);
    free(pack->drain_code);
    free(pack->lines);
    free(pack->toks);
    free(pack->text);
    free(pack->dir);
    free(pack);
}

int qrt_pack_n_kernels(const qrt_pack *pack)
{
    return pack ? pack->n_kernels : 0;
}

int qrt_pack_n_calls(const qrt_pack *pack)
{
    return pack ? pack->n_calls : 0;
}

int qrt_pack_find_call(const qrt_pack *pack, const char *name)
{
    int i;
    for (i = 0; pack && name && i < pack->n_calls; i++)
        if (!strcmp(pack->calls[i].name, name)) return i;
    return -1;
}

int qrt_pack_find_kernel(const qrt_pack *pack, const char *kid)
{
    int i;
    for (i = 0; pack && kid && i < pack->n_kernels; i++)
        if (!strcmp(pack->kernels[i].kid, kid)) return i;
    return -1;
}

int qrt_pack_kernel(const qrt_pack *pack, int k, qrt_kernel_info *out)
{
    const kernel_rec *r;
    if (!pack || !out || k < 0 || k >= pack->n_kernels) return QRT_EARG;
    r = &pack->kernels[k];
    out->kid = r->kid;
    out->version = r->version;
    out->source = r->source;
    out->code_file = r->code_file;
    out->sha256 = r->sha256;
    out->words = r->words;
    out->code = r->code;
    out->n_params = r->n_params;
    out->n_builds = r->n_builds;
    return 0;
}

int qrt_pack_kernel_param(const qrt_pack *pack, int k, int j, const char **name, int *kind, int *dtype)
{
    const kernel_rec *r;
    if (!pack || k < 0 || k >= pack->n_kernels) return QRT_EARG;
    r = &pack->kernels[k];
    if (j < 0 || j >= r->n_params || !name || !kind || !dtype) return QRT_EARG;
    *name = r->params[j].name;
    *kind = r->params[j].kind;
    *dtype = r->params[j].dtype;
    return 0;
}

int qrt_pack_kernel_build(const qrt_pack *pack, int k, int j, int64_t out[7])
{
    const kernel_rec *r;
    if (!pack || k < 0 || k >= pack->n_kernels) return QRT_EARG;
    r = &pack->kernels[k];
    if (j < 0 || j >= r->n_builds || !out) return QRT_EARG;
    memcpy(out, r->builds[j], sizeof r->builds[j]);
    return 0;
}

int qrt_pack_drain(const qrt_pack *pack, qrt_drain_info *out)
{
    if (!pack || !out) return QRT_EARG;
    out->code_file = pack->drain_code_file;
    out->sha256 = pack->drain_sha;
    out->words = pack->drain_words;
    out->code = pack->drain_code;
    out->magic = pack->drain_magic;
    return 0;
}

int qrt_pack_call(const qrt_pack *pack, int c, qrt_call_info *out)
{
    const call_rec *r;
    if (!pack || !out || c < 0 || c >= pack->n_calls) return QRT_EARG;
    r = &pack->calls[c];
    out->name = r->name;
    out->kernel = r->kernel;
    out->n_qpu = r->n_qpu;
    out->timeout_ms = r->timeout_ms;
    out->done_param = r->done_param;
    out->drain = r->drain;
    out->n_args = r->n_args;
    out->n_ptr = r->n_ptr;
    out->done_arg = r->done_arg;
    return 0;
}

int qrt_pack_arg(const qrt_pack *pack, int c, int k, qrt_arg_info *out)
{
    const arg_rec *a;
    if (!pack || !out || c < 0 || c >= pack->n_calls || k < 0 || k >= pack->calls[c].n_args) return QRT_EARG;
    a = &pack->calls[c].args[k];
    out->name = a->name;
    out->kind = a->kind;
    out->dtype = a->dtype;
    out->count = a->count;
    out->role = a->role;
    out->bits = a->bits;
    return 0;
}

int qrt_pack_uniforms(const qrt_pack *pack, int c, const uint32_t *ptr_bus, uint32_t *out)
{
    const call_rec *r;
    uint32_t q, cols;
    int k, j;
    if (!pack || c < 0 || c >= pack->n_calls || !out || (!ptr_bus && pack->calls[c].n_ptr)) return QRT_EARG;
    r = &pack->calls[c];
    cols = 2u + (uint32_t)r->n_args;
    for (q = 0; q < r->n_qpu; q++) {
        uint32_t *row = out + q * cols;
        row[0] = q;
        row[1] = r->n_qpu;
        for (k = 0, j = 0; k < r->n_args; k++)
            row[2 + k] = r->args[k].kind == QRT_KIND_PTR ? ptr_bus[j++] : r->args[k].bits;
    }
    return 0;
}

struct qrt_rt {
    const qrt_pack *pack;
    qrt_ops ops;
    uint32_t done_wait_ms;
    uint32_t poll_us;
    int inited;
    int enabled;
    int broken;
    int ctl_ok;
    uint8_t *ctl_host;
    uint32_t ctl_bus;
    size_t ctl_size;
    uint64_t ctl_handle;
    int data_ok;
    uint8_t *data_host;
    uint32_t data_bus;
    size_t data_size;
    uint64_t data_handle;
    size_t next;
    size_t drain_msg_off;
    size_t call_msg_off;
    size_t drain_uni_off;
    size_t sent_off;
    size_t uni_off;
    size_t drain_code_off;
    size_t *kcode_off;
    int pctr_n;
    uint8_t pctr_src[QRT_PCTR_MAX];
    int pctr_got;
    uint32_t pctr_val[QRT_PCTR_MAX];
    char err[MSG_BYTES];
};

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static size_t up64(size_t x)
{
    return (x + QRT_ALIGN - 1) / QRT_ALIGN * QRT_ALIGN;
}

static const char *ops_msg(const qrt_rt *rt)
{
    const char *m = rt->ops.errmsg ? rt->ops.errmsg(rt->ops.ctx) : NULL;
    return m ? m : "";
}

static int rt_fail(qrt_rt *rt, int code, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static int rt_fail(qrt_rt *rt, int code, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(rt->err, sizeof rt->err, fmt, ap);
    va_end(ap);
    return code;
}

static int teardown(qrt_rt *rt, int enable_first)
{
    int first = 0, r;
    if (enable_first && rt->enabled) {
        r = rt->ops.enable(rt->ops.ctx, 0);
        if (r && !first) first = r;
        rt->enabled = 0;
    }
    if (rt->data_ok) {
        r = rt->ops.free(rt->ops.ctx, rt->data_handle);
        if (r && !first) first = r;
        rt->data_ok = 0;
    }
    if (rt->ctl_ok) {
        r = rt->ops.free(rt->ops.ctx, rt->ctl_handle);
        if (r && !first) first = r;
        rt->ctl_ok = 0;
    }
    if (rt->enabled) {
        r = rt->ops.enable(rt->ops.ctx, 0);
        if (r && !first) first = r;
        rt->enabled = 0;
    }
    if (rt->inited) {
        r = rt->ops.fini(rt->ops.ctx);
        if (r && !first) first = r;
        rt->inited = 0;
    }
    return first;
}

static int region_alloc(qrt_rt *rt, const char *what, size_t size, uint8_t **host, uint32_t *bus, uint64_t *handle, int *ok)
{
    void *h = NULL;
    uint32_t b = 0;
    uint64_t hd = 0;
    int r = rt->ops.alloc(rt->ops.ctx, size, &h, &b, &hd);
    if (r)
        return rt_fail(rt, r == -ENOMEM ? QRT_ENOMEM : QRT_ESYS, "allocating the %s region (%zu bytes) failed (%d): %s", what, size, r, ops_msg(rt));
    *ok = 1;
    *host = h;
    *bus = b;
    *handle = hd;
    if (b == 0 || !h || (uint64_t)b + size > (1ull << 32))
        return rt_fail(rt, QRT_ESYS, "ops returned an invalid %s region: address 0x%08x (%zu bytes), host %p (address 0, beyond 32 bits, or a NULL host is rejected)",
                       what, b, size, h);
    return 0;
}

int qrt_open(qrt_rt **out, const qrt_pack *pack, const qrt_ops *ops, const qrt_opts *opts, char *err, size_t errlen)
{
    qrt_rt *rt;
    size_t data_bytes = opts && opts->data_bytes ? opts->data_bytes : QRT_DEFAULT_DATA_BYTES;
    size_t off, max_cols = 2;
    int rc = 0, i, r;
    uint32_t q, *w;
    if (err && errlen) err[0] = 0;
    if (!out || !pack) {
        if (err && errlen) snprintf(err, errlen, "argument is NULL");
        return QRT_EARG;
    }
    *out = NULL;
    rt = calloc(1, sizeof *rt);
    if (!rt) {
        if (err && errlen) snprintf(err, errlen, "out of memory (runtime object)");
        return QRT_ENOMEM;
    }
    rt->pack = pack;
    rt->ops = ops ? *ops : *qrt_vc4_ops();
    rt->done_wait_ms = opts ? opts->done_wait_ms : 0;
    rt->poll_us = (uint32_t)(POLL_NS / 1000L);
    if (!rt->ops.init || !rt->ops.fini || !rt->ops.enable || !rt->ops.alloc || !rt->ops.free || !rt->ops.execute) {
        rc = rt_fail(rt, QRT_EARG, "an ops function is NULL (all but errmsg are required)");
        goto fail;
    }
    rt->kcode_off = calloc((size_t)pack->n_kernels + 1, sizeof *rt->kcode_off);
    if (!rt->kcode_off) {
        rc = rt_fail(rt, QRT_ENOMEM, "out of memory (instruction word offsets)");
        goto fail;
    }
    for (i = 0; i < pack->n_calls; i++)
        if ((size_t)pack->calls[i].n_args + 2 > max_cols) max_cols = (size_t)pack->calls[i].n_args + 2;
    off = 0;
    rt->drain_msg_off = off;
    off += up64(QRT_MAX_QPU * 8);
    rt->call_msg_off = off;
    off += up64(QRT_MAX_QPU * 8);
    rt->drain_uni_off = off;
    off += up64(QRT_MAX_QPU * 4);
    rt->sent_off = off;
    off += up64(16 * 4);
    rt->uni_off = off;
    off += up64(QRT_MAX_QPU * max_cols * 4);
    rt->drain_code_off = off;
    off += up64((size_t)pack->drain_words * 8);
    for (i = 0; i < pack->n_kernels; i++) {
        rt->kcode_off[i] = off;
        off += up64((size_t)pack->kernels[i].words * 8);
    }
    rt->ctl_size = off + QRT_ALIGN;
    r = rt->ops.init(rt->ops.ctx);
    if (r) {
        rc = rt_fail(rt, QRT_ESYS, "ops init failed (%d): %s", r, ops_msg(rt));
        goto fail;
    }
    rt->inited = 1;
    r = rt->ops.enable(rt->ops.ctx, 1);
    if (r) {
        rc = rt_fail(rt, QRT_ESYS, "enable(1) failed (%d): %s", r, ops_msg(rt));
        goto fail;
    }
    rt->enabled = 1;
    if ((rc = region_alloc(rt, "ctl", rt->ctl_size, &rt->ctl_host, &rt->ctl_bus, &rt->ctl_handle, &rt->ctl_ok))) goto fail;
    if ((rc = region_alloc(rt, "data", data_bytes, &rt->data_host, &rt->data_bus, &rt->data_handle, &rt->data_ok))) goto fail;
    rt->data_size = data_bytes;
    {
        size_t pad = (QRT_ALIGN - rt->ctl_bus % QRT_ALIGN) % QRT_ALIGN;
        rt->drain_msg_off += pad;
        rt->call_msg_off += pad;
        rt->drain_uni_off += pad;
        rt->sent_off += pad;
        rt->uni_off += pad;
        rt->drain_code_off += pad;
        for (i = 0; i < pack->n_kernels; i++) rt->kcode_off[i] += pad;
    }
    memcpy(rt->ctl_host + rt->drain_code_off, pack->drain_code, (size_t)pack->drain_words * 8);
    for (i = 0; i < pack->n_kernels; i++)
        memcpy(rt->ctl_host + rt->kcode_off[i], pack->kernels[i].code, (size_t)pack->kernels[i].words * 8);
    w = (uint32_t *)(rt->ctl_host + rt->drain_uni_off);
    for (q = 0; q < QRT_MAX_QPU; q++) w[q] = rt->ctl_bus + (uint32_t)rt->sent_off;
    w = (uint32_t *)(rt->ctl_host + rt->drain_msg_off);
    for (q = 0; q < QRT_MAX_QPU; q++) {
        w[2 * q] = rt->ctl_bus + (uint32_t)(rt->drain_uni_off + q * 4);
        w[2 * q + 1] = rt->ctl_bus + (uint32_t)rt->drain_code_off;
    }
    rt->next = 0;
    *out = rt;
    return 0;
fail:
    teardown(rt, 0);
    if (err && errlen) snprintf(err, errlen, "%s", rt->err);
    free(rt->kcode_off);
    free(rt);
    return rc;
}

int qrt_alloc(qrt_rt *rt, size_t size, qrt_buf *out)
{
    size_t start;
    if (!rt || !out) return QRT_EARG;
    start = (size_t)((((uint64_t)rt->data_bus + rt->next + QRT_ALIGN - 1) / QRT_ALIGN * QRT_ALIGN) - rt->data_bus);
    if (start > rt->data_size || size > rt->data_size - start)
        return rt_fail(rt, QRT_ENOMEM, "data region is full: requested %zu bytes, %zu bytes left (%zu bytes from the 64-byte boundary, region size %zu bytes)", size,
                       rt->data_size - rt->next, start <= rt->data_size ? rt->data_size - start : 0, rt->data_size);
    out->host = rt->data_host + start;
    out->bus = rt->data_bus + (uint32_t)start;
    out->size = size;
    rt->next = start + size;
    return 0;
}

size_t qrt_mark(const qrt_rt *rt)
{
    return rt ? rt->next : 0;
}

int qrt_release(qrt_rt *rt, size_t mark)
{
    if (!rt) return QRT_EARG;
    if (mark > rt->next) return rt_fail(rt, QRT_EARG, "release mark %zu is beyond the current position %zu (releases must be last-in first-out)", mark, rt->next);
    rt->next = mark;
    return 0;
}

static int in_ctl(const qrt_rt *rt, uint32_t bus, size_t bytes)
{
    return bus != 0 && bus >= rt->ctl_bus && (uint64_t)bus + bytes <= (uint64_t)rt->ctl_bus + rt->ctl_size;
}

static int launch(qrt_rt *rt, const qrt_launch *l, const char *what, double *ms)
{
    double t0 = now_ms();
    int r = rt->ops.execute(rt->ops.ctx, l);
    *ms = now_ms() - t0;
    if (r > 0) {
        rt->broken = 1;
        return rt_fail(rt, QRT_ETIMEOUT, "%s: execute hit the firmware timeout (returned %d, timeout_ms %u); the runtime is now broken", what, r, l->timeout_ms);
    }
    if (r < 0) {
        rt->broken = 1;
        return rt_fail(rt, QRT_ESYS, "%s: execute failed with a system error (%d): %s; the runtime is now broken", what, r, ops_msg(rt));
    }
    return 0;
}

static int run_drain(qrt_rt *rt, double *ms)
{
    qrt_launch l;
    int32_t *s = (int32_t *)(rt->ctl_host + rt->sent_off);
    int i;
    for (i = 0; i < 16; i++) s[i] = (int32_t)(rt->pack->drain_magic + (uint32_t)i);
    l.n_qpu = QRT_MAX_QPU;
    l.msg_bus = rt->ctl_bus + (uint32_t)rt->drain_msg_off;
    l.timeout_ms = QRT_TIMEOUT_MAX_MS;
    l.uniform_words = 1;
    l.code_words = rt->pack->drain_words;
    l.is_drain = 1;
    return launch(rt, &l, "drain", ms);
}

int qrt_pctr_set(qrt_rt *rt, const uint8_t *src, int n)
{
    int i;
    if (!rt) return QRT_EARG;
    rt->err[0] = 0;
    if (n < 0 || n > QRT_PCTR_MAX) return rt_fail(rt, QRT_EARG, "PCTR source count %d is outside 0..%d", n, QRT_PCTR_MAX);
    if (n && !src) return rt_fail(rt, QRT_EARG, "PCTR source list is NULL");
    if (n && (!rt->ops.pctr_open || !rt->ops.pctr_read || !rt->ops.pctr_close))
        return rt_fail(rt, QRT_EARG, "ops has no PCTR functions (pctr_open, pctr_read, pctr_close)");
    for (i = 0; i < n; i++)
        if (src[i] > QRT_PCTR_SRC_MAX) return rt_fail(rt, QRT_EARG, "PCTR source number %u is outside 0..%d", (unsigned)src[i], QRT_PCTR_SRC_MAX);
    for (i = 0; i < n; i++) rt->pctr_src[i] = src[i];
    rt->pctr_n = n;
    rt->pctr_got = 0;
    return 0;
}

int qrt_pctr_get(const qrt_rt *rt, uint32_t *out, int max)
{
    int i, n;
    if (!rt || !out || max <= 0) return 0;
    n = rt->pctr_got < max ? rt->pctr_got : max;
    for (i = 0; i < n; i++) out[i] = rt->pctr_val[i];
    return n;
}

int qrt_set_poll_us(qrt_rt *rt, uint32_t us)
{
    if (!rt || us < 1 || us > 1000) return QRT_EARG;
    rt->poll_us = us;
    return 0;
}

uint32_t qrt_poll_us(const qrt_rt *rt)
{
    return rt ? rt->poll_us : 0;
}

int qrt_drain(qrt_rt *rt, qrt_stats *stats)
{
    double t0 = now_ms(), ms = 0;
    int rc;
    if (!rt) return QRT_EARG;
    rt->err[0] = 0;
    if (rt->broken) return rt_fail(rt, QRT_EBROKEN, "the runtime is broken (after an earlier timeout or system error); close and reopen it");
    rc = run_drain(rt, &ms);
    if (stats) {
        memset(stats, 0, sizeof *stats);
        stats->drain_ms = ms;
        stats->total_ms = now_ms() - t0;
    }
    return rc;
}

int qrt_call_ex(qrt_rt *rt, int call, const qrt_buf *ptr_bufs, int nptr, qrt_stats *stats, int skip_drain)
{
    const call_rec *c;
    const kernel_rec *k;
    uint32_t ptr_bus[64], cols, q, limit, *msg, nset = 0, ndone;
    double t0 = now_ms(), drain_ms = 0, exec_ms = 0, t1, waited = 0;
    volatile uint32_t *done;
    char what[MSG_BYTES / 4];
    qrt_launch l;
    int k_i, j, rc, r, pctr_on = 0;
    if (!rt) return QRT_EARG;
    rt->err[0] = 0;
    rt->pctr_got = 0;
    if (stats) memset(stats, 0, sizeof *stats);
    if (rt->broken) return rt_fail(rt, QRT_EBROKEN, "the runtime is broken (after an earlier timeout or system error); close and reopen it");
    if (call < 0 || call >= rt->pack->n_calls) return rt_fail(rt, QRT_EARG, "call index %d is out of range (%d calls)", call, rt->pack->n_calls);
    c = &rt->pack->calls[call];
    k = &rt->pack->kernels[c->kernel];
    if (nptr != c->n_ptr || !ptr_bufs)
        return rt_fail(rt, QRT_EARG, "call %s: ptr buffer count %d differs from ptr arg count %d", c->name, nptr, c->n_ptr);
    if (c->n_ptr > 64) return rt_fail(rt, QRT_EARG, "call %s: too many ptr args (%d > 64)", c->name, c->n_ptr);
    for (k_i = 0, j = 0; k_i < c->n_args; k_i++) {
        const arg_rec *a = &c->args[k_i];
        const qrt_buf *b;
        if (a->kind != QRT_KIND_PTR) continue;
        b = &ptr_bufs[j++];
        if (b->bus < rt->data_bus || (uint64_t)b->bus + b->size > (uint64_t)rt->data_bus + rt->data_size)
            return rt_fail(rt, QRT_EARG, "call %s: the buffer of ptr arg %s (address 0x%08x, %zu bytes) is outside the data region (starting at 0x%08x, %zu bytes)", c->name,
                           a->name, b->bus, b->size, rt->data_bus, rt->data_size);
        if ((uint8_t *)b->host != rt->data_host + (b->bus - rt->data_bus))
            return rt_fail(rt, QRT_EARG, "call %s: the host of the buffer of ptr arg %s does not match bus 0x%08x (not a host/bus pair returned by qrt_alloc)", c->name, a->name,
                           b->bus);
        if (b->bus % 4)
            return rt_fail(rt, QRT_EARG, "call %s: the buffer of ptr arg %s at address 0x%08x is not 4-byte aligned", c->name, a->name, b->bus);
        if ((uint64_t)b->size < (uint64_t)a->count * 4)
            return rt_fail(rt, QRT_EARG, "call %s: the buffer of ptr arg %s is %zu bytes, less than count %u x 4 = %llu bytes", c->name, a->name, b->size,
                           a->count, (unsigned long long)a->count * 4);
        ptr_bus[j - 1] = b->bus;
    }
    for (k_i = 0, j = 0; k_i < c->done_arg; k_i++)
        if (c->args[k_i].kind == QRT_KIND_PTR) j++;
    done = (volatile uint32_t *)ptr_bufs[j].host;
    ndone = c->args[c->done_arg].count;
    for (q = 0; q < ndone; q++) done[q] = 0;
    cols = 2u + (uint32_t)c->n_args;
    qrt_pack_uniforms(rt->pack, call, ptr_bus, (uint32_t *)(rt->ctl_host + rt->uni_off));
    msg = (uint32_t *)(rt->ctl_host + rt->call_msg_off);
    for (q = 0; q < c->n_qpu; q++) {
        msg[2 * q] = rt->ctl_bus + (uint32_t)(rt->uni_off + q * cols * 4);
        msg[2 * q + 1] = rt->ctl_bus + (uint32_t)rt->kcode_off[c->kernel];
        if (!in_ctl(rt, msg[2 * q], cols * 4) || !in_ctl(rt, msg[2 * q + 1], (size_t)k->words * 8))
            return rt_fail(rt, QRT_EARG, "call %s: the address of message row %u is outside the ctl region", c->name, q);
    }
    l.n_qpu = c->n_qpu;
    l.msg_bus = rt->ctl_bus + (uint32_t)rt->call_msg_off;
    if (!in_ctl(rt, l.msg_bus, (size_t)c->n_qpu * 8)) return rt_fail(rt, QRT_EARG, "call %s: the message address is outside the ctl region", c->name);
    l.timeout_ms = c->timeout_ms < QRT_TIMEOUT_MAX_MS ? c->timeout_ms : QRT_TIMEOUT_MAX_MS;
    l.uniform_words = cols;
    l.code_words = k->words;
    l.is_drain = 0;
    if (c->drain && !skip_drain && (rc = run_drain(rt, &drain_ms))) goto out;
    snprintf(what, sizeof what, "call %s", c->name);
    if (rt->pctr_n) {
        r = rt->ops.pctr_open(rt->ops.ctx, rt->pctr_src, rt->pctr_n);
        if (r) {
            rc = rt_fail(rt, QRT_ESYS, "call %s: PCTR open failed (%d): %s", c->name, r, ops_msg(rt));
            goto out;
        }
        pctr_on = 1;
    }
    if ((rc = launch(rt, &l, what, &exec_ms))) goto out;
    limit = l.timeout_ms;
    if (rt->done_wait_ms && rt->done_wait_ms < limit) limit = rt->done_wait_ms;
    t1 = now_ms();
    for (;;) {
        nset = 0;
        for (q = 0; q < ndone; q++) nset += done[q] == 1;
        waited = now_ms() - t1;
        if (nset == ndone) break;
        if (waited > (double)limit) {
            rt->broken = 1;
            rc = rt_fail(rt, QRT_ETIMEOUT, "call %s: done did not become all ones within %u ms (%u of %u words set); the runtime is now broken", c->name, limit, nset, ndone);
            goto out;
        }
        {
            struct timespec ts = {0, (long)rt->poll_us * 1000L};
            nanosleep(&ts, NULL);
        }
    }
    rc = 0;
    if (pctr_on) {
        r = rt->ops.pctr_read(rt->ops.ctx, rt->pctr_val, rt->pctr_n);
        if (r) rc = rt_fail(rt, QRT_ESYS, "call %s: PCTR read failed (%d): %s", c->name, r, ops_msg(rt));
        else rt->pctr_got = rt->pctr_n;
    }
out:
    if (pctr_on) {
        r = rt->ops.pctr_close(rt->ops.ctx);
        if (r && !rc) {
            rc = rt_fail(rt, QRT_ESYS, "call %s: PCTR close failed (%d): %s", c->name, r, ops_msg(rt));
            rt->pctr_got = 0;
        }
    }
    if (stats) {
        stats->drain_ms = drain_ms;
        stats->exec_ms = exec_ms;
        stats->wait_ms = waited;
        stats->total_ms = now_ms() - t0;
    }
    return rc;
}

int qrt_call(qrt_rt *rt, int call, const qrt_buf *ptr_bufs, int nptr, qrt_stats *stats)
{
    return qrt_call_ex(rt, call, ptr_bufs, nptr, stats, 0);
}

const char *qrt_errmsg(const qrt_rt *rt)
{
    return rt ? rt->err : "";
}

int qrt_is_broken(const qrt_rt *rt)
{
    return rt ? rt->broken : 0;
}

int qrt_close(qrt_rt *rt)
{
    int r;
    if (!rt) return 0;
    r = teardown(rt, rt->broken);
    free(rt->kcode_off);
    free(rt);
    return r ? QRT_ESYS : 0;
}
