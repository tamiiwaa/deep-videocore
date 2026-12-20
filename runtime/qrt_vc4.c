#include "qrt.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <linux/dma-buf.h>

#define MBOX_IOCTL _IOWR(100, 0, char *)
#define TAG_ENABLE_QPU 0x00030012u
#define TAG_EXEC_QPU 0x00030011u
#define VCSM_CMA_ALLOC_NR 0x5a
#define MAX_REGIONS 8
#define V3D_BASE_OFFSET 0xc00000u
#define V3D_PCTRC 0x670u
#define V3D_PCTRE 0x674u
#define V3D_PCTR(i) (0x680u + 8u * (unsigned)(i))
#define V3D_PCTRS(i) (0x684u + 8u * (unsigned)(i))
#define V3D_PCTRE_EN 0x80000000u
#define V3D_MAP_BYTES 0x1000u

// Matches the ioctl ABI of the Raspberry Pi vcsm-cma kernel driver (/dev/vcsm-cma).
struct vcsm_cma_alloc {
    uint32_t size;
    uint32_t num;
    uint32_t cached;
    uint32_t pad;
    char name[32];
    int32_t handle;
    uint32_t vc_handle;
    uint64_t dma_addr;
};
#define VCSM_CMA_IOCTL_ALLOC _IOR('J', VCSM_CMA_ALLOC_NR, struct vcsm_cma_alloc)

typedef struct {
    int used;
    int fd;
    void *p;
    size_t size;
} vc4_region;

typedef struct {
    int vcio;
    int cma;
    vc4_region reg[MAX_REGIONS];
    char err[256];
    volatile uint32_t *v3d;
} vc4_ctx;

static vc4_ctx g_ctx = {-1, -1, {{0, 0, NULL, 0}}, {0}, NULL};

static int mbox_tag(int fd, uint32_t tag, const uint32_t *args, int nargs, uint32_t *ret)
{
    uint32_t buf[32];
    uint32_t ts = (uint32_t)(nargs > 1 ? nargs : 1) * 4;
    int i;
    memset(buf, 0, sizeof buf);
    buf[0] = 24 + ts;
    buf[1] = 0;
    buf[2] = tag;
    buf[3] = ts;
    buf[4] = ts;
    for (i = 0; i < nargs; i++) buf[5 + i] = args[i];
    if (ioctl(fd, MBOX_IOCTL, buf) < 0) return -errno;
    if (buf[1] != 0x80000000u || buf[4] != (0x80000000u | 4u)) return -EPROTO;
    *ret = buf[5];
    return 0;
}

static int vc4_init(void *ctx)
{
    vc4_ctx *c = ctx;
    int e;
    c->vcio = open("/dev/vcio", O_RDONLY);
    if (c->vcio < 0) {
        e = errno;
        snprintf(c->err, sizeof c->err, "cannot open /dev/vcio: %s", strerror(e));
        return -e;
    }
    c->cma = open("/dev/vcsm-cma", O_NONBLOCK | O_RDWR);
    if (c->cma < 0) {
        e = errno;
        snprintf(c->err, sizeof c->err, "cannot open /dev/vcsm-cma: %s", strerror(e));
        close(c->vcio);
        c->vcio = -1;
        return -e;
    }
    return 0;
}

static int vc4_fini(void *ctx)
{
    vc4_ctx *c = ctx;
    if (c->v3d) munmap((void *)c->v3d, V3D_MAP_BYTES);
    c->v3d = NULL;
    if (c->cma >= 0) close(c->cma);
    if (c->vcio >= 0) close(c->vcio);
    c->cma = c->vcio = -1;
    return 0;
}

static int vc4_enable(void *ctx, uint32_t on)
{
    vc4_ctx *c = ctx;
    uint32_t r = 0;
    int rc = mbox_tag(c->vcio, TAG_ENABLE_QPU, &on, 1, &r);
    if (rc) {
        snprintf(c->err, sizeof c->err, "enable_qpu(%u) ioctl failed: %s", on, strerror(-rc));
        return rc;
    }
    if (r) {
        snprintf(c->err, sizeof c->err, "enable_qpu(%u) returned 0x%08x", on, r);
        return -EIO;
    }
    return 0;
}

static int vc4_alloc(void *ctx, size_t size, void **host, uint32_t *bus, uint64_t *handle)
{
    vc4_ctx *c = ctx;
    size_t pg = 4096, sz = (size + pg - 1) & ~(pg - 1);
    struct vcsm_cma_alloc s;
    struct dma_buf_sync sy;
    void *p;
    int i, e;
    for (i = 0; i < MAX_REGIONS && c->reg[i].used; i++) {
    }
    if (i == MAX_REGIONS) {
        snprintf(c->err, sizeof c->err, "too many regions (%d)", MAX_REGIONS);
        return -ENOMEM;
    }
    if (sz > UINT32_MAX) {
        snprintf(c->err, sizeof c->err, "size %zu exceeds 32 bits", size);
        return -EINVAL;
    }
    memset(&s, 0, sizeof s);
    s.size = (uint32_t)sz;
    s.num = 1;
    s.cached = 0;
    strncpy(s.name, "qrt", sizeof s.name - 1);
    if (ioctl(c->cma, VCSM_CMA_IOCTL_ALLOC, &s) < 0) {
        e = errno;
        snprintf(c->err, sizeof c->err, "VCSM-CMA allocation (%zu bytes) failed: %s", sz, strerror(e));
        return -e;
    }
    if (s.handle <= 0 || s.dma_addr >= (1ull << 32)) {
        snprintf(c->err, sizeof c->err, "VCSM-CMA allocation returned invalid values (handle %d, dma_addr 0x%llx)", s.handle, (unsigned long long)s.dma_addr);
        if (s.handle > 0) close(s.handle);
        return -EIO;
    }
    p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_SHARED, s.handle, 0);
    if (p == MAP_FAILED) {
        e = errno;
        snprintf(c->err, sizeof c->err, "mmap of the VCSM-CMA region failed: %s", strerror(e));
        close(s.handle);
        return -e;
    }
    memset(&sy, 0, sizeof sy);
    sy.flags = DMA_BUF_SYNC_START | DMA_BUF_SYNC_RW;
    ioctl(s.handle, DMA_BUF_IOCTL_SYNC, &sy);
    c->reg[i].used = 1;
    c->reg[i].fd = s.handle;
    c->reg[i].p = p;
    c->reg[i].size = sz;
    *host = p;
    *bus = (uint32_t)s.dma_addr;
    *handle = (uint64_t)i + 1;
    return 0;
}

static int vc4_free(void *ctx, uint64_t handle)
{
    vc4_ctx *c = ctx;
    struct dma_buf_sync sy;
    vc4_region *r;
    if (handle < 1 || handle > MAX_REGIONS || !c->reg[handle - 1].used) {
        snprintf(c->err, sizeof c->err, "unknown handle %llu", (unsigned long long)handle);
        return -EINVAL;
    }
    r = &c->reg[handle - 1];
    memset(&sy, 0, sizeof sy);
    sy.flags = DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW;
    ioctl(r->fd, DMA_BUF_IOCTL_SYNC, &sy);
    munmap(r->p, r->size);
    close(r->fd);
    memset(r, 0, sizeof *r);
    return 0;
}

static int vc4_execute(void *ctx, const qrt_launch *l)
{
    vc4_ctx *c = ctx;
    uint32_t a[4] = {l->n_qpu, l->msg_bus, 0, l->timeout_ms}, r = 0;
    int rc = mbox_tag(c->vcio, TAG_EXEC_QPU, a, 4, &r);
    if (rc) {
        snprintf(c->err, sizeof c->err, "execute_qpu ioctl failed: %s", strerror(-rc));
        return rc;
    }
    if (r) return r > (uint32_t)INT_MAX ? INT_MAX : (int)r;
    return 0;
}

static const char *vc4_errmsg(void *ctx)
{
    return ((vc4_ctx *)ctx)->err;
}

static uint32_t dt_ranges(long off)
{
    unsigned char b[4];
    uint32_t v = 0xffffffffu;
    FILE *f = fopen("/proc/device-tree/soc/ranges", "rb");
    if (!f) return v;
    if (fseek(f, off, SEEK_SET) == 0 && fread(b, 1, 4, f) == 4) v = (uint32_t)b[0] << 24 | (uint32_t)b[1] << 16 | (uint32_t)b[2] << 8 | (uint32_t)b[3];
    fclose(f);
    return v;
}

static uint32_t peri_base(void)
{
    uint32_t a = dt_ranges(4);
    if (a == 0) a = dt_ranges(8);
    return a == 0xffffffffu ? 0x20000000u : a;
}

static int v3d_map(vc4_ctx *c)
{
    int fd, e;
    void *p;
    if (c->v3d) return 0;
    fd = open("/dev/mem", O_RDWR | O_SYNC);
    if (fd < 0) {
        e = errno;
        snprintf(c->err, sizeof c->err, "cannot open /dev/mem (PCTR needs root): %s", strerror(e));
        return -e;
    }
    p = mmap(NULL, V3D_MAP_BYTES, PROT_READ | PROT_WRITE, MAP_SHARED, fd, (off_t)(peri_base() + V3D_BASE_OFFSET));
    e = errno;
    close(fd);
    if (p == MAP_FAILED) {
        snprintf(c->err, sizeof c->err, "mmap of the V3D registers failed: %s", strerror(e));
        return -e;
    }
    c->v3d = p;
    return 0;
}

static void v3d_w(vc4_ctx *c, unsigned off, uint32_t v)
{
    c->v3d[off >> 2] = v;
}

static uint32_t v3d_r(vc4_ctx *c, unsigned off)
{
    return c->v3d[off >> 2];
}

static int vc4_pctr_open(void *ctx, const uint8_t *src, int n)
{
    vc4_ctx *c = ctx;
    int i, rc;
    if (n < 0 || n > 16) {
        snprintf(c->err, sizeof c->err, "PCTR source count %d is outside 0..16", n);
        return -EINVAL;
    }
    rc = v3d_map(c);
    if (rc) return rc;
    v3d_w(c, V3D_PCTRE, 0);
    v3d_w(c, V3D_PCTRC, 0xffff);
    for (i = 0; i < 16; i++) v3d_w(c, V3D_PCTR(i), 0);
    for (i = 0; i < 16; i++) v3d_w(c, V3D_PCTRS(i), 0);
    for (i = 0; i < n; i++) v3d_w(c, V3D_PCTRS(i), src[i]);
    v3d_w(c, V3D_PCTRE, V3D_PCTRE_EN | ((1u << n) - 1u));
    return 0;
}

static int vc4_pctr_read(void *ctx, uint32_t *out, int n)
{
    vc4_ctx *c = ctx;
    int i;
    if (!c->v3d || n < 0 || n > 16) {
        snprintf(c->err, sizeof c->err, "PCTR is not open or the count %d is invalid", n);
        return -EINVAL;
    }
    for (i = 0; i < n; i++) out[i] = v3d_r(c, V3D_PCTR(i));
    return 0;
}

static int vc4_pctr_close(void *ctx)
{
    vc4_ctx *c = ctx;
    if (!c->v3d) return 0;
    v3d_w(c, V3D_PCTRE, 0);
    v3d_w(c, V3D_PCTRC, 0xffff);
    return 0;
}

static const qrt_ops g_ops = {&g_ctx,   vc4_init,   vc4_fini,       vc4_enable,    vc4_alloc,      vc4_free,
                              vc4_execute, vc4_errmsg, vc4_pctr_open, vc4_pctr_read, vc4_pctr_close};

const qrt_ops *qrt_vc4_ops(void)
{
    return &g_ops;
}
