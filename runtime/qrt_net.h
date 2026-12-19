#ifndef QRT_NET_H
#define QRT_NET_H

#include "qrt.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QRT_STEP_CALL = 0,
    QRT_GLUE_BIAS_FILL = 1,
    QRT_GLUE_TO_REC = 2,
    QRT_GLUE_TO_BLK = 3,
    QRT_GLUE_FROM_BLK = 4,
    QRT_GLUE_COPY = 5,
    QRT_GLUE_ADD = 6
};

#define QRT_NET_NGLUE 6

enum {
    QRT_NET_DRAIN_ONCE = 0,
    QRT_NET_DRAIN_EVERY = 1
};

typedef struct qrt_net qrt_net;
typedef struct qrt_net_inst qrt_net_inst;

typedef struct {
    int32_t kind;
    int32_t c;
    int32_t h;
    int32_t w;
    int32_t p;
    int32_t cstride;
    int32_t cstride_b;
    int32_t clip;
    int32_t rows;
    int32_t cols;
} qrt_net_glue_args;

typedef struct {
    uint32_t arena_bytes;
    uint32_t weights_bytes;
    int n_steps;
    int n_call;
    int n_glue[QRT_NET_NGLUE];
    uint32_t in_c, in_h, in_w;
    uint32_t out_c, out_h, out_w;
} qrt_net_info;

typedef struct {
    double total_ms;
    double in_ms;
    double out_ms;
    double call_ms;
    double drain_ms, exec_ms, wait_ms;
    int n_call;
    int n_steps;
    double glue_ms[QRT_NET_NGLUE];
    int glue_n[QRT_NET_NGLUE];
} qrt_net_stats;

typedef struct {
    double ms;
    double call_ms, drain_ms, exec_ms, wait_ms;
    double glue_ms;
} qrt_net_step_time;

int qrt_net_load(const char *dir, const qrt_pack *pack, qrt_net **out, char *err, size_t errlen);

void qrt_net_free(qrt_net *net);

int qrt_net_info_get(const qrt_net *net, qrt_net_info *out);

int qrt_net_open(qrt_rt *rt, const qrt_net *net, const void *weights, size_t weights_bytes, qrt_net_inst **out, char *err, size_t errlen);

int qrt_net_run(qrt_net_inst *inst, const void *in, size_t in_bytes, void *out, size_t out_bytes, qrt_net_stats *stats);

int qrt_net_put_input(qrt_net_inst *inst, const void *in, size_t in_bytes);

int qrt_net_run_steps(qrt_net_inst *inst, const void *in, size_t in_bytes, void *out, size_t out_bytes, qrt_net_stats *stats, qrt_net_step_time *steps,
                      int nsteps);

int qrt_net_step_info(const qrt_net *net, int k, const char **name, int *kind);

int qrt_net_set_drain(qrt_net_inst *inst, int mode);

int qrt_net_step(qrt_net_inst *inst, int k, qrt_net_stats *stats);

int qrt_net_blob(const qrt_net_inst *inst, const char *name, qrt_buf *out);

int qrt_net_arena(const qrt_net_inst *inst, qrt_buf *out);

const char *qrt_net_errmsg(const qrt_net_inst *inst);

void qrt_net_close(qrt_net_inst *inst);

int qrt_net_glue_host(const qrt_net_glue_args *g, float *dst, const float *src, const float *src2);

#ifdef __cplusplus
}
#endif

#endif
