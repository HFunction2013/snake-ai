/* CPU reference implementation of the MLP. Plain loops, -O3 friendly. */
#include "net_internal.h"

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

static void cpu_forward(void *impl, const float *x, float *q) {
    NetCpu *n = (NetCpu *)impl;
    for (int j = 0; j < n->hidden; j++) {
        const float *row = n->w1 + (size_t)j * n->in_dim;
        float s = n->b1[j];
        for (int k = 0; k < n->in_dim; k++) s += row[k] * x[k];
        n->h1[j] = s > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < n->hidden; j++) {
        const float *row = n->w2 + (size_t)j * n->hidden;
        float s = n->b2[j];
        for (int k = 0; k < n->hidden; k++) s += row[k] * n->h1[k];
        n->h2[j] = s > 0.0f ? s : 0.0f;
    }
    for (int j = 0; j < n->out_dim; j++) {
        const float *row = n->w3 + (size_t)j * n->hidden;
        float s = n->b3[j];
        for (int k = 0; k < n->hidden; k++) s += row[k] * n->h2[k];
        q[j] = s;
    }
}

static void cpu_forward_batch(void *impl, const float *xs, int batch, float *q) {
    NetCpu *n = (NetCpu *)impl;
    for (int b = 0; b < batch; b++) {
        cpu_forward(impl, xs + (size_t)b * n->in_dim, q + (size_t)b * n->out_dim);
    }
}

static void cpu_copy(void *dst_impl, void *src_impl) {
    NetCpu *dst = (NetCpu *)dst_impl;
    NetCpu *src = (NetCpu *)src_impl;
    memcpy(dst->params, src->params, sizeof(float) * (size_t)dst->nparams);
    memcpy(dst->adam_m, src->adam_m, sizeof(float) * (size_t)dst->nparams);
    memcpy(dst->adam_v, src->adam_v, sizeof(float) * (size_t)dst->nparams);
    dst->adam_t = src->adam_t;
}

static void cpu_train_batch(void *impl, const float *states, const int *actions,
                            const float *targets, int batch, float lr, float huber_delta) {
    NetCpu *n = (NetCpu *)impl;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float qbuf[64];

    memset(n->grads, 0, sizeof(float) * (size_t)n->nparams);

    for (int b = 0; b < batch; b++) {
        const float *x = states + (size_t)b * n->in_dim;
        float *q = qbuf;
        int heap_q = 0;
        if (n->out_dim > 64) {
            q = (float *)malloc(sizeof(float) * (size_t)n->out_dim);
            if (!q) return;
            heap_q = 1;
        }
        cpu_forward(impl, x, q);

        int a = actions[b];
        if (a >= 0 && a < n->out_dim) {
            float d = net_td_grad(q[a], targets[b], huber_delta);

            for (int k = 0; k < n->hidden; k++) n->dw3[(size_t)a * n->hidden + k] += d * n->h2[k];
            n->db3[a] += d;

            for (int k = 0; k < n->hidden; k++)
                n->dh2[k] = n->h2[k] > 0.0f ? d * n->w3[(size_t)a * n->hidden + k] : 0.0f;

            for (int j = 0; j < n->hidden; j++) {
                float g = n->dh2[j];
                if (g == 0.0f) continue;
                float *row = n->dw2 + (size_t)j * n->hidden;
                for (int k = 0; k < n->hidden; k++) row[k] += g * n->h1[k];
                n->db2[j] += g;
            }
            for (int k = 0; k < n->hidden; k++) {
                float s = 0.0f;
                for (int j = 0; j < n->hidden; j++)
                    s += n->dh2[j] * n->w2[(size_t)j * n->hidden + k];
                n->dh1[k] = n->h1[k] > 0.0f ? s : 0.0f;
            }
            for (int j = 0; j < n->hidden; j++) {
                float g = n->dh1[j];
                if (g == 0.0f) continue;
                float *row = n->dw1 + (size_t)j * n->in_dim;
                for (int k = 0; k < n->in_dim; k++) row[k] += g * x[k];
                n->db1[j] += g;
            }
        }
        if (heap_q) free(q);
    }

    float scale = 1.0f / (float)batch;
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
