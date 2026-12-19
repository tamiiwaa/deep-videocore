#ifndef QRT_H
#define QRT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    QRT_OK = 0,
    QRT_EFORMAT = -1,
    QRT_EARG = -2,
    QRT_ENOMEM = -3,
    QRT_ESYS = -4,
    QRT_ETIMEOUT = -5,
    QRT_EBROKEN = -6
};

#define QRT_MAX_QPU 12
#define QRT_TIMEOUT_MAX_MS 900
#define QRT_DEFAULT_DATA_BYTES (32u * 1024u * 1024u)
#define QRT_ALIGN 64u
#define QRT_PCTR_MAX 16
#define QRT_PCTR_SRC_MAX 31

enum { QRT_KIND_PTR = 0, QRT_KIND_INT = 1, QRT_KIND_FLOAT = 2 };
enum { QRT_DTYPE_FLOAT32 = 0, QRT_DTYPE_INT32 = 1 };
enum { QRT_ROLE_NONE = 0, QRT_ROLE_IN = 1, QRT_ROLE_OUT = 2, QRT_ROLE_INOUT = 3, QRT_ROLE_DONE = 4 };

typedef struct qrt_pack qrt_pack;
typedef struct qrt_rt qrt_rt;

typedef struct {
    const char *kid;
    const char *version;
    const char *source;
    const char *code_file;
    const char *sha256;
    uint32_t words;
    const uint8_t *code;
    int n_params;
    int n_builds;
} qrt_kernel_info;

typedef struct {
    const char *code_file;
    const char *sha256;
    uint32_t words;
    const uint8_t *code;
    uint32_t magic;
} qrt_drain_info;

typedef struct {
    const char *name;
    int kernel;
    uint32_t n_qpu;
    uint32_t timeout_ms;
    const char *done_param;
    int drain;
    int n_args;
    int n_ptr;
    int done_arg;
} qrt_call_info;

typedef struct {
    const char *name;
    // QRT_KIND_*
    int kind;
    int dtype;
    uint32_t count;
    int role;
    uint32_t bits;
} qrt_arg_info;

int qrt_pack_load(const char *dir, qrt_pack **out, char *err, size_t errlen);

void qrt_pack_free(qrt_pack *pack);

int qrt_pack_n_kernels(const qrt_pack *pack);

int qrt_pack_n_calls(const qrt_pack *pack);

int qrt_pack_find_call(const qrt_pack *pack, const char *name);

int qrt_pack_find_kernel(const qrt_pack *pack, const char *kid);

int qrt_pack_kernel(const qrt_pack *pack, int k, qrt_kernel_info *out);

int qrt_pack_kernel_param(const qrt_pack *pack, int k, int j, const char **name, int *kind, int *dtype);

int qrt_pack_kernel_build(const qrt_pack *pack, int k, int j, int64_t out[7]);

int qrt_pack_drain(const qrt_pack *pack, qrt_drain_info *out);

int qrt_pack_call(const qrt_pack *pack, int c, qrt_call_info *out);

int qrt_pack_arg(const qrt_pack *pack, int c, int k, qrt_arg_info *out);

int qrt_pack_uniforms(const qrt_pack *pack, int c, const uint32_t *ptr_bus, uint32_t *out);

typedef struct {
    uint32_t n_qpu;
    uint32_t msg_bus;
    uint32_t timeout_ms;
    uint32_t uniform_words;
    uint32_t code_words;
    uint32_t is_drain;
} qrt_launch;

typedef struct {
    void *ctx;
    int (*init)(void *ctx);
    int (*fini)(void *ctx);
    int (*enable)(void *ctx, uint32_t on);
    int (*alloc)(void *ctx, size_t size, void **host, uint32_t *bus, uint64_t *handle);
    int (*free)(void *ctx, uint64_t handle);
    int (*execute)(void *ctx, const qrt_launch *launch);
    const char *(*errmsg)(void *ctx);
    int (*pctr_open)(void *ctx, const uint8_t *src, int n);
    int (*pctr_read)(void *ctx, uint32_t *out, int n);
    int (*pctr_close)(void *ctx);
} qrt_ops;

typedef struct {
    size_t data_bytes;
    uint32_t done_wait_ms;
} qrt_opts;

typedef struct {
    void *host;
    uint32_t bus;
    size_t size;
} qrt_buf;

typedef struct {
    double drain_ms;
    double exec_ms;
    double wait_ms;
    double total_ms;
} qrt_stats;

int qrt_open(qrt_rt **out, const qrt_pack *pack, const qrt_ops *ops, const qrt_opts *opts, char *err, size_t errlen);

int qrt_alloc(qrt_rt *rt, size_t size, qrt_buf *out);

size_t qrt_mark(const qrt_rt *rt);

int qrt_release(qrt_rt *rt, size_t mark);

int qrt_call(qrt_rt *rt, int call, const qrt_buf *ptr_bufs, int nptr, qrt_stats *stats);

int qrt_call_ex(qrt_rt *rt, int call, const qrt_buf *ptr_bufs, int nptr, qrt_stats *stats, int skip_drain);

int qrt_pctr_set(qrt_rt *rt, const uint8_t *src, int n);

int qrt_pctr_get(const qrt_rt *rt, uint32_t *out, int max);

int qrt_set_poll_us(qrt_rt *rt, uint32_t us);

uint32_t qrt_poll_us(const qrt_rt *rt);

int qrt_drain(qrt_rt *rt, qrt_stats *stats);

const char *qrt_errmsg(const qrt_rt *rt);

int qrt_is_broken(const qrt_rt *rt);

int qrt_close(qrt_rt *rt);

const qrt_ops *qrt_vc4_ops(void);

int qrt_cli_main(int argc, char **argv, const qrt_ops *ops);

#ifdef __cplusplus
}
#endif

#endif
