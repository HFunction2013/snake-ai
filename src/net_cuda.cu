/* CUDA backend for the same 14-128-128-4 MLP used on the CPU.
 *
 * Every layer is a batched matrix multiply; weights keep the host layout
 * [out][in], so `k_linear` is one dot product per (sample, output) pair.
 * Gradients are one thread per parameter summing over the batch, which is fine
 * at DQN batch sizes (32..256).
 */
#ifdef SNAKE_CUDA

#include "net_internal.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int in_dim;
    int hidden;
    int out_dim;
    int nparams;
    int max_batch;

    float *d_params; /* w1, b1, w2, b2, w3, b3 (same layout as the CPU backend) */
    float *d_grads;
    float *d_adam_m;
    float *d_adam_v;
    int adam_t;

    float *d_x;
    float *d_h1;
    float *d_h2;
    float *d_q;
    float *d_dq;
    float *d_dh1;
    float *d_dh2;
} NetCuda;

/* ---------------------------------------------------------------- kernels */

__global__ void k_linear(const float *x, int xdim, const float *w, const float *b, int nout,
                         int batch, int relu, float *out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * nout) return;
    int smp = idx / nout;
    int j = idx - smp * nout;
    const float *xrow = x + (size_t)smp * xdim;
    const float *wrow = w + (size_t)j * xdim;
    float s = b[j];
    for (int k = 0; k < xdim; k++) s += wrow[k] * xrow[k];
    out[idx] = (relu && s <= 0.0f) ? 0.0f : s;
}

/* dq[b][j] = (j == action[b]) ? clamp(q - target) : 0 */
__global__ void k_dq(const float *q, const int *actions, const float *targets, int batch, int out,
                     float huber, float *dq) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * out) return;
    int smp = idx / out;
    int j = idx - smp * out;
    float e = 0.0f;
    if (j == actions[smp]) {
        e = q[idx] - targets[smp];
        if (huber > 0.0f) {
            if (e > huber) e = huber;
            else if (e < -huber) e = -huber;
        }
    }
    dq[idx] = e;
}

/* dW[j][k] = sum_b dy[b][j] * prev[b][k] */
__global__ void k_backward_weight(const float *dy, const float *prev, int batch, int nout,
                                  int ndim, float *dw) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nout * ndim) return;
    int j = idx / ndim;
    int k = idx - j * ndim;
    float g = 0.0f;
    for (int b = 0; b < batch; b++) g += dy[(size_t)b * nout + j] * prev[(size_t)b * ndim + k];
    dw[idx] = g;
}

/* db[j] = sum_b dy[b][j] */
__global__ void k_backward_bias(const float *dy, int batch, int nout, float *db) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nout) return;
    float g = 0.0f;
    for (int b = 0; b < batch; b++) g += dy[(size_t)b * nout + j];
    db[j] = g;
}

/* dprev[b][k] = relu'(act[b][k]) * sum_j dy[b][j] * w[j][k] */
__global__ void k_backward_input(const float *dy, const float *w, const float *act, int batch,
                                 int nout, int ndim, float *dprev) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batch * ndim) return;
    int smp = idx / ndim;
    int k = idx - smp * ndim;
    float s = 0.0f;
    for (int j = 0; j < nout; j++) s += dy[(size_t)smp * nout + j] * w[(size_t)j * ndim + k];
    dprev[idx] = act[idx] > 0.0f ? s : 0.0f;
}

/* Adam over the whole parameter block. */
__global__ void k_adam(float *p, const float *g, float *m, float *v, int n, float inv_batch,
                       float lr_adj, float beta1, float beta2, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i] * inv_batch;
    float mi = beta1 * m[i] + (1.0f - beta1) * gi;
    float vi = beta2 * v[i] + (1.0f - beta2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= lr_adj * mi / (sqrtf(vi) + eps);
}

__global__ void k_copy(float *dst, const float *src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

/* ------------------------------------------------------------- allocation */

static void free_device(NetCuda *n) {
    if (!n) return;
    cudaFree(n->d_params);
    cudaFree(n->d_grads);
    cudaFree(n->d_adam_m);
    cudaFree(n->d_adam_v);
    cudaFree(n->d_x);
    cudaFree(n->d_h1);
    cudaFree(n->d_h2);
    cudaFree(n->d_q);
    cudaFree(n->d_dq);
    cudaFree(n->d_dh1);
    cudaFree(n->d_dh2);
}

static int ensure_batch(NetCuda *n, int batch) {
    if (batch <= n->max_batch) return 0;
    int nb = batch < 256 ? 256 : batch;
    cudaFree(n->d_x);
    cudaFree(n->d_h1);
    cudaFree(n->d_h2);
    cudaFree(n->d_q);
    cudaFree(n->d_dq);
    cudaFree(n->d_dh1);
    cudaFree(n->d_dh2);
    n->d_x = n->d_h1 = n->d_h2 = n->d_q = n->d_dq = n->d_dh1 = n->d_dh2 = NULL;
    int ok = cudaMalloc((void **)&n->d_x, sizeof(float) * (size_t)nb * n->in_dim) == cudaSuccess &&
             cudaMalloc((void **)&n->d_h1, sizeof(float) * (size_t)nb * n->hidden) == cudaSuccess &&
             cudaMalloc((void **)&n->d_h2, sizeof(float) * (size_t)nb * n->hidden) == cudaSuccess &&
             cudaMalloc((void **)&n->d_q, sizeof(float) * (size_t)nb * n->out_dim) == cudaSuccess &&
             cudaMalloc((void **)&n->d_dq, sizeof(float) * (size_t)nb * n->out_dim) == cudaSuccess &&
             cudaMalloc((void **)&n->d_dh1, sizeof(float) * (size_t)nb * n->hidden) == cudaSuccess &&
             cudaMalloc((void **)&n->d_dh2, sizeof(float) * (size_t)nb * n->hidden) == cudaSuccess;
    if (!ok) return -1;
    n->max_batch = nb;
    return 0;
}

void *net_cuda_create(int in_dim, int hidden, int out_dim, unsigned seed, char *err,
                      size_t err_len) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        if (err) snprintf(err, err_len, "no CUDA device available");
        return NULL;
    }

    NetCuda *n = (NetCuda *)calloc(1, sizeof(NetCuda));
    if (!n) {
        if (err) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    n->in_dim = in_dim;
    n->hidden = hidden;
    n->out_dim = out_dim;
    n->nparams = net_param_count_for(in_dim, hidden, out_dim);

    size_t np = (size_t)n->nparams;
    float *host = (float *)malloc(sizeof(float) * np);
    if (!host) {
        free(n);
        if (err) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    net_host_init_params(in_dim, hidden, out_dim, seed, host);

    int ok = cudaMalloc((void **)&n->d_params, sizeof(float) * np) == cudaSuccess &&
             cudaMalloc((void **)&n->d_grads, sizeof(float) * np) == cudaSuccess &&
             cudaMalloc((void **)&n->d_adam_m, sizeof(float) * np) == cudaSuccess &&
             cudaMalloc((void **)&n->d_adam_v, sizeof(float) * np) == cudaSuccess &&
             cudaMemcpy(n->d_params, host, sizeof(float) * np, cudaMemcpyHostToDevice) ==
                 cudaSuccess &&
             cudaMemset(n->d_adam_m, 0, sizeof(float) * np) == cudaSuccess &&
             cudaMemset(n->d_adam_v, 0, sizeof(float) * np) == cudaSuccess &&
             cudaMemset(n->d_grads, 0, sizeof(float) * np) == cudaSuccess && ensure_batch(n, 8) == 0;
    free(host);
    if (!ok) {
        free_device(n);
        free(n);
        if (err) snprintf(err, err_len, "CUDA allocation failed");
        return NULL;
    }
    return n;
}

/* --------------------------------------------------------------- vtable ops */

static void cuda_destroy(void *impl) {
    NetCuda *n = (NetCuda *)impl;
    if (!n) return;
    free_device(n);
    free(n);
}

static int cuda_forward_dev(NetCuda *n, const float *xs, int batch) {
    if (ensure_batch(n, batch) != 0) return -1;
    int in = n->in_dim, hidden = n->hidden, out = n->out_dim;
    float *w1 = n->d_params;
    float *b1 = w1 + (size_t)hidden * in;
    float *w2 = b1 + hidden;
    float *b2 = w2 + (size_t)hidden * hidden;
    float *w3 = b2 + hidden;
    float *b3 = w3 + (size_t)out * hidden;

    int block = 128;
    int gridh = (batch * hidden + block - 1) / block;
    int gridq = (batch * out + block - 1) / block;

    if (xs &&
        cudaMemcpy(n->d_x, xs, sizeof(float) * (size_t)batch * in, cudaMemcpyHostToDevice) !=
            cudaSuccess)
        return -1;
    k_linear<<<gridh, block>>>(n->d_x, in, w1, b1, hidden, batch, 1, n->d_h1);
    k_linear<<<gridh, block>>>(n->d_h1, hidden, w2, b2, hidden, batch, 1, n->d_h2);
    k_linear<<<gridq, block>>>(n->d_h2, hidden, w3, b3, out, batch, 0, n->d_q);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

static void cuda_forward(void *impl, const float *x, float *q) {
    NetCuda *n = (NetCuda *)impl;
    if (cuda_forward_dev(n, x, 1) != 0) return;
    cudaMemcpy(q, n->d_q, sizeof(float) * (size_t)n->out_dim, cudaMemcpyDeviceToHost);
}

static void cuda_forward_batch(void *impl, const float *xs, int batch, float *q) {
    NetCuda *n = (NetCuda *)impl;
    if (batch <= 0) return;
    if (cuda_forward_dev(n, xs, batch) != 0) return;
    cudaMemcpy(q, n->d_q, sizeof(float) * (size_t)batch * n->out_dim, cudaMemcpyDeviceToHost);
}

static void cuda_copy(void *dst_impl, void *src_impl) {
    NetCuda *d = (NetCuda *)dst_impl;
    NetCuda *s = (NetCuda *)src_impl;
    size_t bytes = sizeof(float) * (size_t)d->nparams;
    int block = 128;
    int grid = (d->nparams + block - 1) / block;
    k_copy<<<grid, block>>>(d->d_params, s->d_params, d->nparams);
    k_copy<<<grid, block>>>(d->d_adam_m, s->d_adam_m, d->nparams);
    k_copy<<<grid, block>>>(d->d_adam_v, s->d_adam_v, d->nparams);
    (void)bytes;
    d->adam_t = s->adam_t;
}

static void cuda_train_batch(void *impl, const float *states, const int *actions,
                             const float *targets, int batch, float lr, float huber_delta) {
    NetCuda *n = (NetCuda *)impl;
    if (batch <= 0) return;
    int in = n->in_dim, hidden = n->hidden, out = n->out_dim;
    size_t np = (size_t)n->nparams;

    float *w1 = n->d_params;
    float *b1 = w1 + (size_t)hidden * in;
    float *w2 = b1 + hidden;
    float *b2 = w2 + (size_t)hidden * hidden;
    float *w3 = b2 + hidden;
    float *b3 = w3 + (size_t)out * hidden;

    float *dw1 = n->d_grads;
    float *db1 = dw1 + (size_t)hidden * in;
    float *dw2 = db1 + hidden;
    float *db2 = dw2 + (size_t)hidden * hidden;
    float *dw3 = db2 + hidden;
    float *db3 = dw3 + (size_t)out * hidden;

    if (ensure_batch(n, batch) != 0) return;
    if (cudaMemset(n->d_grads, 0, sizeof(float) * np) != cudaSuccess) return;
    if (cuda_forward_dev(n, states, batch) != 0) return;

    int *d_actions = NULL;
    float *d_targets = NULL;
    if (cudaMalloc((void **)&d_actions, sizeof(int) * (size_t)batch) != cudaSuccess) return;
    if (cudaMalloc((void **)&d_targets, sizeof(float) * (size_t)batch) != cudaSuccess) {
        cudaFree(d_actions);
        return;
    }
    cudaMemcpy(d_actions, actions, sizeof(int) * (size_t)batch, cudaMemcpyHostToDevice);
    cudaMemcpy(d_targets, targets, sizeof(float) * (size_t)batch, cudaMemcpyHostToDevice);

    int block = 128;
    int gridq = (batch * out + block - 1) / block;
    int gridh = (batch * hidden + block - 1) / block;
    k_dq<<<gridq, block>>>(n->d_q, d_actions, d_targets, batch, out, huber_delta, n->d_dq);
    cudaFree(d_actions);
    cudaFree(d_targets);

    /* Output layer. */
    k_backward_weight<<<(out * hidden + block - 1) / block, block>>>(n->d_dq, n->d_h2, batch, out,
                                                                    hidden, dw3);
    k_backward_bias<<<(out + 63) / 64, 64>>>(n->d_dq, batch, out, db3);
    /* Hidden layer 2. */
    k_backward_input<<<gridh, block>>>(n->d_dq, w3, n->d_h2, batch, out, hidden, n->d_dh2);
    k_backward_weight<<<(hidden * hidden + block - 1) / block, block>>>(n->d_dh2, n->d_h1, batch,
                                                                      hidden, hidden, dw2);
    k_backward_bias<<<(hidden + 63) / 64, 64>>>(n->d_dh2, batch, hidden, db2);
    /* Hidden layer 1. */
    k_backward_input<<<gridh, block>>>(n->d_dh2, w2, n->d_h1, batch, hidden, hidden, n->d_dh1);
    k_backward_weight<<<(hidden * in + block - 1) / block, block>>>(n->d_dh1, n->d_x, batch, hidden,
                                                                   in, dw1);
    k_backward_bias<<<(hidden + 63) / 64, 64>>>(n->d_dh1, batch, hidden, db1);

    n->adam_t++;
    const float beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    float bc1 = 1.0f - powf(beta1, (float)n->adam_t);
    float bc2 = 1.0f - powf(beta2, (float)n->adam_t);
    float lr_adj = lr * sqrtf(bc2) / bc1;
    k_adam<<<(n->nparams + block - 1) / block, block>>>(n->d_params, n->d_grads, n->d_adam_m,
                                                       n->d_adam_v, n->nparams,
                                                       1.0f / (float)batch, lr_adj, beta1, beta2,
                                                       eps);
    cudaDeviceSynchronize();
}

static void cuda_get_params(void *impl, float *out) {
    NetCuda *n = (NetCuda *)impl;
    cudaMemcpy(out, n->d_params, sizeof(float) * (size_t)n->nparams, cudaMemcpyDeviceToHost);
}

static void cuda_set_params(void *impl, const float *in) {
    NetCuda *n = (NetCuda *)impl;
    cudaMemcpy(n->d_params, in, sizeof(float) * (size_t)n->nparams, cudaMemcpyHostToDevice);
}

static void cuda_get_grads(void *impl, float *out) {
    NetCuda *n = (NetCuda *)impl;
    cudaMemcpy(out, n->d_grads, sizeof(float) * (size_t)n->nparams, cudaMemcpyDeviceToHost);
}

static void cuda_get_opt(void *impl, float *m_out, float *v_out, int *t_out) {
    NetCuda *n = (NetCuda *)impl;
    size_t bytes = sizeof(float) * (size_t)n->nparams;
    if (m_out) cudaMemcpy(m_out, n->d_adam_m, bytes, cudaMemcpyDeviceToHost);
    if (v_out) cudaMemcpy(v_out, n->d_adam_v, bytes, cudaMemcpyDeviceToHost);
    if (t_out) *t_out = n->adam_t;
}

static void cuda_set_opt(void *impl, const float *m, const float *v, int t) {
    NetCuda *n = (NetCuda *)impl;
    size_t bytes = sizeof(float) * (size_t)n->nparams;
    if (m) cudaMemcpy(n->d_adam_m, m, bytes, cudaMemcpyHostToDevice);
    if (v) cudaMemcpy(n->d_adam_v, v, bytes, cudaMemcpyHostToDevice);
    n->adam_t = t;
}

static void cuda_adam_reset(void *impl) {
    NetCuda *n = (NetCuda *)impl;
    cudaMemset(n->d_adam_m, 0, sizeof(float) * (size_t)n->nparams);
    cudaMemset(n->d_adam_v, 0, sizeof(float) * (size_t)n->nparams);
    n->adam_t = 0;
}

const NetVTable net_cuda_vtable = {
    cuda_destroy,
    cuda_forward,
    cuda_forward_batch,
    cuda_copy,
    cuda_train_batch,
    cuda_get_params,
    cuda_set_params,
    cuda_get_grads,
    cuda_get_opt,
    cuda_set_opt,
    cuda_adam_reset,
};

#endif /* SNAKE_CUDA */
