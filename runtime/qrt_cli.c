//   qrt_cli run --pack DIR --call NAME --in DIR [--out DIR] [--repeat N] [--data-mib N] [--dry] [--pctr SET]
//   qrt_cli bench-drain --pack DIR [--repeat N] [--data-mib N]
//   qrt_cli net-run --pack DIR --net DIR --weights FILE --in FILE --out FILE [--repeat N] [--data-mib N] [--dry] [--per-step] [--drain once|every]
#include "qrt.h"
#include "qrt_net.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define MAX_PTR 64
static const uint8_t PCTR_S1[] = {13, 16, 17, 18, 19};
static const uint8_t PCTR_S2[] = {24, 25, 26, 27, 28, 29};

typedef struct {
    const char *cmd;
    const char *pack;
    const char *call;
    const char *in;
    const char *out;
    int repeat;
    int data_mib;
    int dry;
    int per_step;
    int drain_mode;
    int drain_given;
    int poll_us;
    const char *net;
    const char *weights;
    int pctr_n;
    uint8_t pctr_src[QRT_PCTR_MAX];
    const qrt_ops *ops;
} cli_args;

static double now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec / 1e6;
}

static int usage(const char *why)
{
    fprintf(stderr, "qrt_cli: %s\n", why);
    fprintf(stderr, "usage: qrt_cli run --pack DIR --call NAME --in DIR [--out DIR] [--repeat N] [--data-mib N] [--dry] [--pctr SET] [--poll-us N]\n"
                    "       qrt_cli bench-drain --pack DIR [--repeat N] [--data-mib N]\n"
                    "       qrt_cli net-run --pack DIR --net DIR --weights FILE --in FILE --out FILE [--repeat N] [--data-mib N] [--dry] [--per-step] [--drain once|every] [--poll-us N]\n");
    return 2;
}

static int add_pctr(cli_args *a, uint8_t v)
{
    if (a->pctr_n >= QRT_PCTR_MAX) return 1;
    a->pctr_src[a->pctr_n++] = v;
    return 0;
}

static int parse_pctr(const char *text, cli_args *a)
{
    char buf[256], *tok, *save = NULL;
    size_t i;
    if (strlen(text) >= sizeof buf) return usage("--pctr SET is too long");
    snprintf(buf, sizeof buf, "%s", text);
    a->pctr_n = 0;
    for (tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        int over = 0;
        if (!strcmp(tok, "s1") || !strcmp(tok, "all"))
            for (i = 0; i < sizeof PCTR_S1; i++) over |= add_pctr(a, PCTR_S1[i]);
        if (!strcmp(tok, "s2") || !strcmp(tok, "all"))
            for (i = 0; i < sizeof PCTR_S2; i++) over |= add_pctr(a, PCTR_S2[i]);
        if (strcmp(tok, "s1") && strcmp(tok, "s2") && strcmp(tok, "all")) {
            char *end = NULL;
            long v = strtol(tok, &end, 10);
            if (!*tok || *end || v < 0 || v > QRT_PCTR_SRC_MAX) return usage("--pctr sources must be integers 0..31, or s1, s2, all");
            over |= add_pctr(a, (uint8_t)v);
        }
        if (over) return usage("--pctr has more than 16 sources");
    }
    if (!a->pctr_n) return usage("--pctr has no sources");
    return 0;
}

static int parse(int argc, char **argv, cli_args *a)
{
    int i;
    memset(a, 0, sizeof *a);
    a->repeat = 1;
    if (argc < 2) return usage("missing subcommand");
    a->cmd = argv[1];
    if (strcmp(a->cmd, "run") && strcmp(a->cmd, "bench-drain") && strcmp(a->cmd, "net-run")) return usage("unknown subcommand");
    for (i = 2; i < argc; i++) {
        const char *k = argv[i];
        const char *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!strcmp(k, "--dry")) {
            a->dry = 1;
            continue;
        }
        if (!strcmp(k, "--per-step")) {
            a->per_step = 1;
            continue;
        }
        if (!v) return usage("missing option value");
        if (!strcmp(k, "--pack")) a->pack = v;
        else if (!strcmp(k, "--call")) a->call = v;
        else if (!strcmp(k, "--in")) a->in = v;
        else if (!strcmp(k, "--out")) a->out = v;
        else if (!strcmp(k, "--repeat")) a->repeat = atoi(v);
        else if (!strcmp(k, "--data-mib")) a->data_mib = atoi(v);
        else if (!strcmp(k, "--net")) a->net = v;
        else if (!strcmp(k, "--weights")) a->weights = v;
        else if (!strcmp(k, "--pctr")) {
            int rc = parse_pctr(v, a);
            if (rc) return rc;
        } else if (!strcmp(k, "--drain")) {
            if (!strcmp(v, "once")) a->drain_mode = QRT_NET_DRAIN_ONCE;
            else if (!strcmp(v, "every")) a->drain_mode = QRT_NET_DRAIN_EVERY;
            else return usage("--drain must be once or every");
            a->drain_given = 1;
        } else if (!strcmp(k, "--poll-us")) {
            char *end = NULL;
            long n = strtol(v, &end, 10);
            if (!*v || *end || n < 1 || n > 1000) return usage("--poll-us must be an integer from 1 to 1000");
            a->poll_us = (int)n;
        } else return usage("unknown option");
        i++;
    }
    if (!a->pack) return usage("missing --pack");
    if (a->repeat < 1) return usage("--repeat must be 1 or more");
    if (a->data_mib < 0) return usage("--data-mib must be 0 or more");
    if (!strcmp(a->cmd, "run")) {
        if (!a->call || !a->in) return usage("run needs --call and --in");
        if (!a->dry && !a->out) return usage("run needs --out (unless --dry)");
    } else if (a->pctr_n) {
        return usage("--pctr is only for run");
    }
    if (a->drain_given && strcmp(a->cmd, "net-run")) return usage("--drain is only for net-run");
    if (a->poll_us && !strcmp(a->cmd, "bench-drain")) return usage("--poll-us is only for run and net-run");
    if (!strcmp(a->cmd, "net-run")) {
        if (!a->net || !a->weights || !a->in) return usage("net-run needs --net, --weights and --in");
        if (!a->dry && !a->out) return usage("net-run needs --out (unless --dry)");
    }
    return 0;
}

static unsigned char *read_all(const char *path, size_t *len)
{
    FILE *f = fopen(path, "rb");
    long sz;
    unsigned char *b;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    b = malloc(sz > 0 ? (size_t)sz : 1);
    if (!b || sz < 0 || fread(b, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        free(b);
        return NULL;
    }
    fclose(f);
    *len = (size_t)sz;
    return b;
}

static int set_poll(qrt_rt *rt, int us)
{
    int rc = qrt_set_poll_us(rt, (uint32_t)us);
    if (rc) {
        fprintf(stderr, "qrt_cli: setting --poll-us failed (%d): %s\n", rc, qrt_errmsg(rt));
        return rc;
    }
    printf("QRT poll_us=%u\n", (unsigned)qrt_poll_us(rt));
    return 0;
}

static int cmd_run(const cli_args *a, const qrt_pack *pack)
{
    int c = qrt_pack_find_call(pack, a->call), k, j, n = 0, rc = 0, ret = 0;
    qrt_call_info ci;
    qrt_arg_info ai[MAX_PTR];
    unsigned char *src[MAX_PTR] = {0};
    size_t len[MAX_PTR];
    qrt_buf bufs[MAX_PTR];
    qrt_rt *rt = NULL;
    qrt_opts opts;
    qrt_stats st;
    char path[4096], err[1024];
    double t0;
    if (c < 0) {
        fprintf(stderr, "qrt_cli: unknown call: %s\n", a->call);
        return 2;
    }
    qrt_pack_call(pack, c, &ci);
    if (ci.n_ptr > MAX_PTR) {
        fprintf(stderr, "qrt_cli: too many ptr args (%d)\n", ci.n_ptr);
        return 2;
    }
    for (k = 0; k < ci.n_args; k++) {
        qrt_arg_info x;
        qrt_pack_arg(pack, c, k, &x);
        if (x.kind != QRT_KIND_PTR) continue;
        ai[n] = x;
        snprintf(path, sizeof path, "%s/%s.bin", a->in, x.name);
        src[n] = read_all(path, &len[n]);
        if (!src[n]) {
            fprintf(stderr, "qrt_cli: input not found: %s (%s)\n", path, strerror(errno));
            ret = 2;
            goto out;
        }
        if (len[n] != (size_t)x.count * 4) {
            fprintf(stderr, "qrt_cli: input %s is %zu bytes, expected count %u x 4 = %zu bytes\n", path, len[n], x.count, (size_t)x.count * 4);
            n++;
            ret = 2;
            goto out;
        }
        n++;
    }
    if (a->dry) {
        printf("QRT dry ok call=%s nptr=%d\n", ci.name, n);
        goto out;
    }
    memset(&opts, 0, sizeof opts);
    opts.data_bytes = (size_t)a->data_mib * 1024 * 1024;
    t0 = now_ms();
    rc = qrt_open(&rt, pack, a->ops, &opts, err, sizeof err);
    if (rc) {
        fprintf(stderr, "qrt_cli: open failed (%d): %s\n", rc, err);
        ret = 1;
        goto out;
    }
    printf("QRT open_ms=%.3f\n", now_ms() - t0);
    if (a->poll_us && (rc = set_poll(rt, a->poll_us))) {
        ret = 1;
        goto close;
    }
    if (a->pctr_n && (rc = qrt_pctr_set(rt, a->pctr_src, a->pctr_n))) {
        fprintf(stderr, "qrt_cli: setting up PCTR failed (%d): %s\n", rc, qrt_errmsg(rt));
        ret = 1;
        goto close;
    }
    for (j = 0; j < n; j++) {
        rc = qrt_alloc(rt, len[j], &bufs[j]);
        if (rc) {
            fprintf(stderr, "qrt_cli: alloc failed (%d): %s\n", rc, qrt_errmsg(rt));
            ret = 1;
            goto close;
        }
    }
    for (k = 0; k < a->repeat; k++) {
        for (j = 0; j < n; j++) memcpy(bufs[j].host, src[j], len[j]);
        rc = qrt_call(rt, c, bufs, n, &st);
        if (rc) {
            fprintf(stderr, "qrt_cli: call failed (%d): %s\n", rc, qrt_errmsg(rt));
            ret = 1;
            goto close;
        }
        printf("QRT launch %d drain_ms=%.3f exec_ms=%.3f wait_ms=%.3f total_ms=%.3f\n", k, st.drain_ms, st.exec_ms, st.wait_ms, st.total_ms);
        if (a->pctr_n) {
            uint32_t pv[QRT_PCTR_MAX];
            int np = qrt_pctr_get(rt, pv, QRT_PCTR_MAX), g;
            if (np != a->pctr_n) {
                fprintf(stderr, "qrt_cli: got %d PCTR values for %d sources\n", np, a->pctr_n);
                ret = 1;
                goto close;
            }
            printf("QRT pctr %d", k);
            for (g = 0; g < np; g++) printf(" c%u=%u", (unsigned)a->pctr_src[g], (unsigned)pv[g]);
            printf("\n");
        }
    }
    mkdir(a->out, 0755);
    for (j = 0; j < n; j++) {
        FILE *f;
        snprintf(path, sizeof path, "%s/%s.bin", a->out, ai[j].name);
        f = fopen(path, "wb");
        if (!f || fwrite(bufs[j].host, 1, len[j], f) != len[j]) {
            fprintf(stderr, "qrt_cli: cannot write the output: %s\n", path);
            if (f) fclose(f);
            ret = 1;
            goto close;
        }
        fclose(f);
    }
close:
    t0 = now_ms();
    rc = qrt_close(rt);
    printf("QRT close_ms=%.3f\n", now_ms() - t0);
    if (rc && !ret) ret = 1;
out:
    for (j = 0; j < MAX_PTR; j++) free(src[j]);
    return ret;
}

static int cmd_bench_drain(const cli_args *a, const qrt_pack *pack)
{
    qrt_rt *rt = NULL;
    qrt_opts opts;
    qrt_stats st;
    char err[1024];
    double t0;
    int k, rc, ret = 0;
    memset(&opts, 0, sizeof opts);
    opts.data_bytes = (size_t)a->data_mib * 1024 * 1024;
    t0 = now_ms();
    rc = qrt_open(&rt, pack, a->ops, &opts, err, sizeof err);
    if (rc) {
        fprintf(stderr, "qrt_cli: open failed (%d): %s\n", rc, err);
        return 1;
    }
    printf("QRT open_ms=%.3f\n", now_ms() - t0);
    for (k = 0; k < a->repeat; k++) {
        rc = qrt_drain(rt, &st);
        if (rc) {
            fprintf(stderr, "qrt_cli: drain failed (%d): %s\n", rc, qrt_errmsg(rt));
            ret = 1;
            break;
        }
        printf("QRT drain %d exec_ms=%.3f\n", k, st.drain_ms);
    }
    t0 = now_ms();
    rc = qrt_close(rt);
    printf("QRT close_ms=%.3f\n", now_ms() - t0);
    return rc && !ret ? 1 : ret;
}

static const char *kind_str(int kind, const char *name, char *buf, size_t n)
{
    if (kind == QRT_STEP_CALL) return "call";
    snprintf(buf, n, "glue_%s", name);
    return buf;
}

static int cmd_net_run(const cli_args *a, const qrt_pack *pack)
{
    qrt_net *net = NULL;
    qrt_net_info ni;
    qrt_net_inst *inst = NULL;
    qrt_net_stats st;
    qrt_rt *rt = NULL;
    qrt_opts opts;
    unsigned char *w = NULL, *in = NULL, *out = NULL;
    size_t wlen = 0, inlen = 0, need;
    char err[1024];
    qrt_net_step_time *stimes = NULL;
    double t0;
    int rc, k, g, ret = 0;
    rc = qrt_net_load(a->net, pack, &net, err, sizeof err);
    if (rc) {
        fprintf(stderr, "qrt_cli: cannot read net.meta (%d): %s\n", rc, err);
        return 2;
    }
    qrt_net_info_get(net, &ni);
    w = read_all(a->weights, &wlen);
    if (!w) {
        fprintf(stderr, "qrt_cli: weights not found: %s (%s)\n", a->weights, strerror(errno));
        ret = 2;
        goto out;
    }
    if (wlen != ni.weights_bytes) {
        fprintf(stderr, "qrt_cli: weights %s are %zu bytes, but net.meta says %u bytes\n", a->weights, wlen, ni.weights_bytes);
        ret = 2;
        goto out;
    }
    in = read_all(a->in, &inlen);
    if (!in) {
        fprintf(stderr, "qrt_cli: input not found: %s (%s)\n", a->in, strerror(errno));
        ret = 2;
        goto out;
    }
    need = (size_t)ni.in_c * ni.in_h * ni.in_w * 4;
    if (inlen != need) {
        fprintf(stderr, "qrt_cli: input %s is %zu bytes, expected %u x %u x %u x 4 = %zu bytes\n", a->in, inlen, ni.in_c, ni.in_h, ni.in_w, need);
        ret = 2;
        goto out;
    }
    if (a->dry) {
        printf("QRT net dry ok steps=%d call=%d", ni.n_steps, ni.n_call);
        for (g = 0; g < QRT_NET_NGLUE; g++) printf(" glue%d=%d", g + 1, ni.n_glue[g]);
        printf(" arena=%u weights=%u\n", ni.arena_bytes, ni.weights_bytes);
        if (a->per_step)
            for (k = 0; k < ni.n_steps; k++) {
                const char *nm = "";
                char kb[64];
                int kd = 0;
                qrt_net_step_info(net, k, &nm, &kd);
                printf("QRT step - %d %s %s\n", k, nm, kind_str(kd, nm, kb, sizeof kb));
            }
        goto out;
    }
    if (a->per_step) {
        stimes = calloc((size_t)ni.n_steps + 1, sizeof *stimes);
        if (!stimes) {
            fprintf(stderr, "qrt_cli: malloc failed\n");
            ret = 1;
            goto out;
        }
    }
    need = (size_t)ni.out_c * ni.out_h * ni.out_w * 4;
    out = malloc(need);
    if (!out) {
        fprintf(stderr, "qrt_cli: malloc failed\n");
        ret = 1;
        goto out;
    }
    memset(&opts, 0, sizeof opts);
    opts.data_bytes = (size_t)a->data_mib * 1024 * 1024;
    t0 = now_ms();
    rc = qrt_open(&rt, pack, a->ops, &opts, err, sizeof err);
    if (rc) {
        fprintf(stderr, "qrt_cli: open failed (%d): %s\n", rc, err);
        ret = 1;
        goto out;
    }
    if (a->poll_us && (rc = set_poll(rt, a->poll_us))) {
        ret = 1;
        goto close;
    }
    rc = qrt_net_open(rt, net, w, wlen, &inst, err, sizeof err);
    if (rc) {
        fprintf(stderr, "qrt_cli: net open failed (%d): %s\n", rc, err);
        ret = 1;
        goto close;
    }
    rc = qrt_net_set_drain(inst, a->drain_mode);
    if (rc) {
        fprintf(stderr, "qrt_cli: setting the drain mode failed (%d): %s\n", rc, qrt_net_errmsg(inst));
        ret = 1;
        goto close;
    }
    printf("QRT open_ms=%.3f\n", now_ms() - t0);
    for (k = 0; k < a->repeat; k++) {
        rc = qrt_net_run_steps(inst, in, inlen, out, need, &st, stimes, stimes ? ni.n_steps : 0);
        if (rc) {
            fprintf(stderr, "qrt_cli: net run failed (%d): %s\n", rc, qrt_net_errmsg(inst));
            ret = 1;
            goto close;
        }
        printf("QRT net %d total_ms=%.3f call_ms=%.3f drain_ms=%.3f exec_ms=%.3f wait_ms=%.3f glue_ms=%.3f", k, st.total_ms, st.call_ms, st.drain_ms,
               st.exec_ms, st.wait_ms, st.glue_ms[0] + st.glue_ms[1] + st.glue_ms[2] + st.glue_ms[3] + st.glue_ms[4] + st.glue_ms[5]);
        printf(" glue_bias_fill_ms=%.3f glue_to_rec_ms=%.3f glue_to_blk_ms=%.3f glue_from_blk_ms=%.3f glue_copy_ms=%.3f glue_add_ms=%.3f", st.glue_ms[0],
               st.glue_ms[1], st.glue_ms[2], st.glue_ms[3], st.glue_ms[4], st.glue_ms[5]);
        printf(" in_ms=%.3f out_ms=%.3f calls=%d steps=%d\n", st.in_ms, st.out_ms, st.n_call, st.n_steps);
        if (stimes)
            for (g = 0; g < ni.n_steps; g++) {
                const char *nm = "";
                char kb[64];
                int kd = 0;
                qrt_net_step_info(net, g, &nm, &kd);
                printf("QRT step %d %d %s %s ms=%.3f call_ms=%.3f drain_ms=%.3f exec_ms=%.3f wait_ms=%.3f glue_ms=%.3f\n", k, g, nm, kind_str(kd, nm, kb, sizeof kb),
                       stimes[g].ms, stimes[g].call_ms, stimes[g].drain_ms, stimes[g].exec_ms, stimes[g].wait_ms, stimes[g].glue_ms);
            }
    }
    {
        FILE *f = fopen(a->out, "wb");
        if (!f || fwrite(out, 1, need, f) != need) {
            fprintf(stderr, "qrt_cli: cannot write the output: %s\n", a->out);
            if (f) fclose(f);
            ret = 1;
            goto close;
        }
        fclose(f);
    }
close:
    qrt_net_close(inst);
    t0 = now_ms();
    rc = qrt_close(rt);
    printf("QRT close_ms=%.3f\n", now_ms() - t0);
    if (rc && !ret) ret = 1;
out:
    free(w);
    free(in);
    free(out);
    free(stimes);
    qrt_net_free(net);
    return ret;
}

int qrt_cli_main(int argc, char **argv, const qrt_ops *ops)
{
    cli_args a;
    qrt_pack *pack = NULL;
    char err[1024];
    int rc = parse(argc, argv, &a);
    if (rc) return rc;
    a.ops = ops;
    rc = qrt_pack_load(a.pack, &pack, err, sizeof err);
    if (rc) {
        fprintf(stderr, "qrt_cli: cannot read the pack (%d): %s\n", rc, err);
        return 2;
    }
    if (!strcmp(a.cmd, "run")) rc = cmd_run(&a, pack);
    else if (!strcmp(a.cmd, "net-run")) rc = cmd_net_run(&a, pack);
    else rc = cmd_bench_drain(&a, pack);
    fflush(stdout);
    qrt_pack_free(pack);
    return rc;
}

#ifndef QRT_CLI_NO_MAIN
int main(int argc, char **argv)
{
    return qrt_cli_main(argc, argv, NULL);
}
#endif
