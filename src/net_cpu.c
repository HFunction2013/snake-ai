/* CPU reference implementation of the MLP. Plain loops, -O3 friendly. */
#include "net_internal.h"
#include "port.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int in_dim;
    int hidden;
    int out_dim;
    int nparams;

    float *params; /* w1, b1, w2, b2, w3, b3 */
    float *grads;
    float *adam_m;
    float *adam_v;
    int adam_t;

    float *w1, *b1, *w2, *b2, *w3, *b3;
    float *dw1, *db1, *dw2, *db2, *dw3, *db3;

    float *h1;
    float *h2;
    float *dh1;
    float *dh2;
} NetCpu;

/* Persistent CPU worker pool shared by all NetCpu instances in this process.
 * Per-thread scratch buffers and partial gradient accumulators live here so a
 * parallel batch never touches another thread's state. */
static PortPool *g_pool = NULL;
static int g_pool_n = 0;
static int g_shape_in = 0, g_shape_hidden = 0, g_shape_out = 0, g_shape_np = 0;
static float **g_h1 = NULL, **g_h2 = NULL, **g_dh1 = NULL, **g_dh2 = NULL, **g_partial = NULL;

static void pool_free_scratch(void) {
    if (!g_pool) return;
    for (int t = 0; t < g_pool_n; t++) {
        free(g_h1[t]); free(g_h2[t]); free(g_dh1[t]); free(g_dh2[t]); free(g_partial[t]);
    }
    free(g_h1); free(g_h2); free(g_dh1); free(g_dh2); free(g_partial);
    g_h1 = g_h2 = g_dh1 = g_dh2 = g_partial = NULL;
}

/* Returns the number of worker threads available (1 means serial fallback). */
static int pool_ensure(NetCpu *n) {
    if (g_pool && g_shape_in == n->in_dim && g_shape_hidden == n->hidden &&
        g_shape_out == n->out_dim && g_shape_np == n->nparams) {
        return g_pool_n;
    }
    if (g_pool) {
        port_pool_destroy(g_pool);
        g_pool = NULL;
        pool_free_scratch();
    }

    int nt;
    const char *override = getenv("SNAKE_POOL_THREADS");
    if (override && *override) {
        nt = atoi(override);
        if (nt < 1) nt = 1;
    } else {
        int hw = port_hardware_threads();
        nt = hw > 8 ? 8 : hw;
        if (nt < 2) nt = 1;
    }
    g_shape_in = n->in_dim;
    g_shape_hidden = n->hidden;
    g_shape_out = n->out_dim;
    g_shape_np = n->nparams;
    g_pool_n = nt;
    if (nt <= 1) return 1;

    g_pool = port_pool_create(nt);
    if (!g_pool) { g_pool_n = 1; return 1; }

    size_t np = (size_t)n->nparams;
    g_h1 = (float **)calloc((size_t)nt, sizeof(float *));
    g_h2 = (float **)calloc((size_t)nt, sizeof(float *));
    g_dh1 = (float **)calloc((size_t)nt, sizeof(float *));
    g_dh2 = (float **)calloc((size_t)nt, sizeof(float *));
    g_partial = (float **)calloc((size_t)nt, sizeof(float *));
    for (int t = 0; t < nt; t++) {
        g_h1[t] = (float *)calloc((size_t)n->hidden, sizeof(float));
        g_h2[t] = (float *)calloc((size_t)n->hidden, sizeof(float));
        g_dh1[t] = (float *)calloc((size_t)n->hidden, sizeof(float));
        g_dh2[t] = (float *)calloc((size_t)n->hidden, sizeof(float));
        g_partial[t] = (float *)calloc(np, sizeof(float));
    }
    return nt;
}

static void bind_views(NetCpu *n) {
    float *p = n->params;
    n->w1 = p;
    n->b1 = p + (size_t)n->hidden * n->in_dim;
    n->w2 = n->b1 + n->hidden;
    n->b2 = n->w2 + (size_t)n->hidden * n->hidden;
    n->w3 = n->b2 + n->hidden;
    n->b3 = n->w3 + (size_t)n->out_dim * n->hidden;

    float *g = n->grads;
    n->dw1 = g;
    n->db1 = g + (size_t)n->hidden * n->in_dim;
    n->dw2 = n->db1 + n->hidden;
    n->db2 = n->dw2 + (size_t)n->hidden * n->hidden;
    n->dw3 = n->db2 + n->hidden;
    n->db3 = n->dw3 + (size_t)n->out_dim * n->hidden;
}

static void cpu_destroy(void *impl) {
    NetCpu *n = (NetCpu *)impl;
    if (!n) return;
    free(n->params);
    free(n->grads);
    free(n->adam_m);
    free(n->adam_v);
    free(n->h1);
    free(n->h2);
    free(n->dh1);
    free(n->dh2);
    free(n);
}

void *net_cpu_create(int in_dim, int hidden, int out_dim, unsigned seed, char *err,
                     size_t err_len) {
    NetCpu *n = (NetCpu *)calloc(1, sizeof(NetCpu));
    if (!n) {
        if (err) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    n->in_dim = in_dim;
    n->hidden = hidden;
    n->out_dim = out_dim;
    n->nparams = net_param_count_for(in_dim, hidden, out_dim);

    size_t np = (size_t)n->nparams;
    n->params = (float *)calloc(np, sizeof(float));
    n->grads = (float *)calloc(np, sizeof(float));
    n->adam_m = (float *)calloc(np, sizeof(float));
    n->adam_v = (float *)calloc(np, sizeof(float));
    n->h1 = (float *)calloc((size_t)hidden, sizeof(float));
    n->h2 = (float *)calloc((size_t)hidden, sizeof(float));
    n->dh1 = (float *)calloc((size_t)hidden, sizeof(float));
    n->dh2 = (float *)calloc((size_t)hidden, sizeof(float));
    if (!n->params || !n->grads || !n->adam_m || !n->adam_v || !n->h1 || !n->h2 || !n->dh1 ||
        !n->dh2) {
        cpu_destroy(n);
        if (err) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    bind_views(n);
    net_host_init_params(in_dim, hidden, out_dim, seed, n->params);
    return n;
}

static void forward_sample(const NetCpu *n, float *h1, float *h2, const float *x, float *q) {
    for (int j = 0; j < n->hidden; j++) {
        const float *row = n->w1 + (size_t)j * n->in_dim;
        float s = n->b1[j];
        for (int k = 0; k < n->in_dim; k++) s += row[k] * x[k];
        h1[j] = s > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < n->hidden; j++) {
        const float *row = n->w2 + (size_t)j * n->hidden;
        float s = n->b2[j];
        for (int k = 0; k < n->hidden; k++) s += row[k] * h1[k];
        h2[j] = s > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < n->out_dim; j++) {
        const float *row = n->w3 + (size_t)j * n->hidden;
        float s = n->b3[j];
        for (int k = 0; k < n->hidden; k++) s += row[k] * h2[k];
        q[j] = s;
    }
}

static void cpu_forward(void *impl, const float *x, float *q) {
    NetCpu *n = (NetCpu *)impl;
    forward_sample(n, n->h1, n->h2, x, q);
}

typedef struct {
    const NetCpu *n;
    const float *xs;
    float *q;
} FwdJob;

static void fwd_chunk(void *arg, int tid, int begin, int end) {
    FwdJob *j = (FwdJob *)arg;
    const NetCpu *n = j->n;
    float *h1 = g_h1[tid];
    float *h2 = g_h2[tid];
    for (int i = begin; i < end; i++) {
        forward_sample(n, h1, h2, j->xs + (size_t)i * n->in_dim,
                       j->q + (size_t)i * n->out_dim);
    }
}

static void cpu_forward_batch(void *impl, const float *xs, int batch, float *q) {
    NetCpu *n = (NetCpu *)impl;
    int nt = pool_ensure(n);
    if (nt <= 1 || batch <= 1) {
        for (int b = 0; b < batch; b++) {
            cpu_forward(impl, xs + (size_t)b * n->in_dim, q + (size_t)b * n->out_dim);
        }
        return;
    }
    FwdJob job = {n, xs, q};
    port_pool_parallel(g_pool, fwd_chunk, &job, batch);
}

static void cpu_copy(void *dst_impl, void *src_impl) {
    NetCpu *dst = (NetCpu *)dst_impl;
    NetCpu *src = (NetCpu *)src_impl;
    memcpy(dst->params, src->params, sizeof(float) * (size_t)dst->nparams);
    memcpy(dst->adam_m, src->adam_m, sizeof(float) * (size_t)dst->nparams);
    memcpy(dst->adam_v, src->adam_v, sizeof(float) * (size_t)dst->nparams);
    dst->adam_t = src->adam_t;
}

typedef struct {
    const NetCpu *n;
    const float *states;
    const int *actions;
    const float *targets;
    float huber;
} TrainJob;

/* Accumulate one sample's gradients into g (n->grads or a per-thread partial). */
static void sample_grad(const NetCpu *n, float *h1, float *h2, float *dh1, float *dh2,
                        float *g, const float *x, int a, float target, float huber, float *q) {
    forward_sample(n, h1, h2, x, q);
    if (a < 0 || a >= n->out_dim) return;

    const ptrdiff_t off_db1 = n->db1 - n->grads;
    const ptrdiff_t off_dw2 = n->dw2 - n->grads;
    const ptrdiff_t off_db2 = n->db2 - n->grads;
    const ptrdiff_t off_dw3 = n->dw3 - n->grads;
    const ptrdiff_t off_db3 = n->db3 - n->grads;
    float *dw1 = g;
    float *db1 = g + off_db1;
    float *dw2 = g + off_dw2;
    float *db2 = g + off_db2;
    float *dw3 = g + off_dw3;
    float *db3 = g + off_db3;

    float d = net_td_grad(q[a], target, huber);

    for (int k = 0; k < n->hidden; k++) dw3[(size_t)a * n->hidden + k] += d * h2[k];
    db3[a] += d;

    for (int k = 0; k < n->hidden; k++)
        dh2[k] = h2[k] > 0.0f ? d * n->w3[(size_t)a * n->hidden + k] : 0.0f;

    for (int j = 0; j < n->hidden; j++) {
        float gv = dh2[j];
        if (gv == 0.0f) continue;
        float *row = dw2 + (size_t)j * n->hidden;
        for (int k = 0; k < n->hidden; k++) row[k] += gv * h1[k];
        db2[j] += gv;
    }
    for (int k = 0; k < n->hidden; k++) {
        float s = 0.0f;
        for (int j = 0; j < n->hidden; j++)
            s += dh2[j] * n->w2[(size_t)j * n->hidden + k];
        dh1[k] = h1[k] > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < n->hidden; j++) {
        float gv = dh1[j];
        if (gv == 0.0f) continue;
        float *row = dw1 + (size_t)j * n->in_dim;
        for (int k = 0; k < n->in_dim; k++) row[k] += gv * x[k];
        db1[j] += gv;
    }
}

static void train_chunk(void *arg, int tid, int begin, int end) {
    TrainJob *j = (TrainJob *)arg;
    const NetCpu *n = j->n;
    float *h1 = g_h1[tid], *h2 = g_h2[tid], *dh1 = g_dh1[tid], *dh2 = g_dh2[tid];
    float *partial = g_partial[tid];
    float qbuf[64];
    float *q = qbuf;
    int heap_q = 0;
    if (n->out_dim > 64) {
        q = (float *)malloc(sizeof(float) * (size_t)n->out_dim);
        if (!q) return;
        heap_q = 1;
    }
    for (int i = begin; i < end; i++) {
        sample_grad(n, h1, h2, dh1, dh2, partial,
                    j->states + (size_t)i * n->in_dim, j->actions[i], j->targets[i],
                    j->huber, q);
    }
    if (heap_q) free(q);
}

static void adam_step(NetCpu *n, float lr, float scale) {
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    n->adam_t++;
    float bc1 = 1.0f - (float)pow((double)beta1, (double)n->adam_t);
    float bc2 = 1.0f - (float)pow((double)beta2, (double)n->adam_t);
    float step = lr * (float)sqrt((double)bc2) / bc1;
    for (int i = 0; i < n->nparams; i++) {
        float g = n->grads[i] * scale;
        float m = beta1 * n->adam_m[i] + (1.0f - beta1) * g;
        float v = beta2 * n->adam_v[i] + (1.0f - beta2) * g * g;
        n->adam_m[i] = m;
        n->adam_v[i] = v;
        n->params[i] -= step * m / (float)(sqrt((double)v) + (double)eps);
    }
}

static void cpu_train_batch(void *impl, const float *states, const int *actions,
                            const float *targets, int batch, float lr, float huber_delta) {
    NetCpu *n = (NetCpu *)impl;
    if (batch <= 0) return;
    int nt = pool_ensure(n);
    float scale = 1.0f / (float)batch;

    if (nt <= 1) {
        memset(n->grads, 0, sizeof(float) * (size_t)n->nparams);
        float qbuf[64];
        float *q = qbuf;
        int heap_q = 0;
        if (n->out_dim > 64) {
            q = (float *)malloc(sizeof(float) * (size_t)n->out_dim);
            if (!q) return;
            heap_q = 1;
        }
        for (int b = 0; b < batch; b++) {
            sample_grad(n, n->h1, n->h2, n->dh1, n->dh2, n->grads,
                        states + (size_t)b * n->in_dim, actions[b], targets[b],
                        huber_delta, q);
        }
        if (heap_q) free(q);
        adam_step(n, lr, scale);
        return;
    }

    size_t np = (size_t)n->nparams;
    for (int t = 0; t < nt; t++) memset(g_partial[t], 0, sizeof(float) * np);

    TrainJob job = {n, states, actions, targets, huber_delta};
    port_pool_parallel(g_pool, train_chunk, &job, batch);

    memset(n->grads, 0, sizeof(float) * np);
    for (int i = 0; i < n->nparams; i++) {
        float s = 0.0f;
        for (int t = 0; t < nt; t++) s += g_partial[t][i];
        n->grads[i] = s;
    }
    adam_step(n, lr, scale);
}

static void cpu_get_params(void *impl, float *out) {
    NetCpu *n = (NetCpu *)impl;
    memcpy(out, n->params, sizeof(float) * (size_t)n->nparams);
}

static void cpu_set_params(void *impl, const float *in) {
    NetCpu *n = (NetCpu *)impl;
    memcpy(n->params, in, sizeof(float) * (size_t)n->nparams);
}

static void cpu_get_grads(void *impl, float *out) {
    NetCpu *n = (NetCpu *)impl;
    memcpy(out, n->grads, sizeof(float) * (size_t)n->nparams);
}

static void cpu_get_opt(void *impl, float *m_out, float *v_out, int *t_out) {
    NetCpu *n = (NetCpu *)impl;
    if (m_out) memcpy(m_out, n->adam_m, sizeof(float) * (size_t)n->nparams);
    if (v_out) memcpy(v_out, n->adam_v, sizeof(float) * (size_t)n->nparams);
    if (t_out) *t_out = n->adam_t;
}

static void cpu_set_opt(void *impl, const float *m, const float *v, int t) {
    NetCpu *n = (NetCpu *)impl;
    if (m) memcpy(n->adam_m, m, sizeof(float) * (size_t)n->nparams);
    if (v) memcpy(n->adam_v, v, sizeof(float) * (size_t)n->nparams);
    n->adam_t = t;
}

static void cpu_adam_reset(void *impl) {
    NetCpu *n = (NetCpu *)impl;
    memset(n->adam_m, 0, sizeof(float) * (size_t)n->nparams);
    memset(n->adam_v, 0, sizeof(float) * (size_t)n->nparams);
    n->adam_t = 0;
}

const NetVTable net_cpu_vtable = {
    cpu_destroy,
    cpu_forward,
    cpu_forward_batch,
    cpu_copy,
    cpu_train_batch,
    cpu_get_params,
    cpu_set_params,
    cpu_get_grads,
    cpu_get_opt,
    cpu_set_opt,
    cpu_adam_reset,
};
