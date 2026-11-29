#include "net_internal.h"
#include "rng.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int net_param_count_for(int in_dim, int hidden, int out_dim) {
    return hidden * in_dim + hidden + hidden * hidden + hidden + out_dim * hidden + out_dim;
}

static void fill_glorot(float *dst, int n_out, int n_in, Rng *rng) {
    float limit = (float)sqrt(6.0 / (double)(n_out + n_in));
    for (int i = 0; i < n_out * n_in; i++) {
        dst[i] = (rng_uniform(rng) * 2.0f - 1.0f) * limit;
    }
}

void net_host_init_params(int in_dim, int hidden, int out_dim, unsigned seed, float *params) {
    Rng rng = rng_seed(seed);
    float *w1 = params;
    float *b1 = w1 + hidden * in_dim;
    float *w2 = b1 + hidden;
    float *b2 = w2 + hidden * hidden;
    float *w3 = b2 + hidden;
    float *b3 = w3 + out_dim * hidden;

    fill_glorot(w1, hidden, in_dim, &rng);
    fill_glorot(w2, hidden, hidden, &rng);
    fill_glorot(w3, out_dim, hidden, &rng);
    memset(b1, 0, sizeof(float) * (size_t)hidden);
    memset(b2, 0, sizeof(float) * (size_t)hidden);
    memset(b3, 0, sizeof(float) * (size_t)out_dim);
}

Net *net_create(NetDevice device, int in_dim, int hidden, int out_dim, unsigned seed,
                char *err, size_t err_len) {
    void *impl = NULL;
    const NetVTable *vt = NULL;
    const char *name = NULL;

    if (in_dim <= 0 || hidden <= 0 || out_dim <= 0 || hidden > 2048) {
        if (err) snprintf(err, err_len, "invalid network shape %d-%d-%d", in_dim, hidden, out_dim);
        return NULL;
    }

    if (device == NET_DEVICE_CPU) {
        impl = net_cpu_create(in_dim, hidden, out_dim, seed, err, err_len);
        vt = &net_cpu_vtable;
        name = "cpu";
#ifdef SNAKE_CUDA
    } else if (device == NET_DEVICE_CUDA) {
        impl = net_cuda_create(in_dim, hidden, out_dim, seed, err, err_len);
        vt = &net_cuda_vtable;
        name = "cuda";
#endif
    } else {
        if (err) snprintf(err, err_len, "CUDA backend not compiled in; rebuild with CUDA=1");
        return NULL;
    }

    if (!impl) return NULL;

    Net *net = (Net *)calloc(1, sizeof(Net));
    if (!net) {
        vt->destroy(impl);
        if (err) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    net->vt = vt;
    net->impl = impl;
    net->in_dim = in_dim;
    net->hidden = hidden;
    net->out_dim = out_dim;
    net->device = device;
    net->device_name = name;
    return net;
}

void net_destroy(Net *net) {
    if (!net) return;
    net->vt->destroy(net->impl);
    free(net);
}

int net_in_dim(const Net *net) { return net->in_dim; }
int net_hidden(const Net *net) { return net->hidden; }
int net_out_dim(const Net *net) { return net->out_dim; }
const char *net_device_name(const Net *net) { return net->device_name; }
int net_param_count(const Net *net) {
    return net_param_count_for(net->in_dim, net->hidden, net->out_dim);
}

void net_forward(Net *net, const float *x, float *q) { net->vt->forward(net->impl, x, q); }
void net_forward_batch(Net *net, const float *xs, int batch, float *q) {
    net->vt->forward_batch(net->impl, xs, batch, q);
}
void net_copy(Net *dst, const Net *src) { dst->vt->copy(dst->impl, src->impl); }
void net_train_batch(Net *net, const float *states, const int *actions, const float *targets,
                     int batch, float lr, float huber_delta) {
    net->vt->train_batch(net->impl, states, actions, targets, batch, lr, huber_delta);
}
void net_get_params(const Net *net, float *out) { net->vt->get_params(net->impl, out); }
void net_set_params(Net *net, const float *in) { net->vt->set_params(net->impl, in); }
void net_get_grads(const Net *net, float *out) { net->vt->get_grads(net->impl, out); }
void net_get_optimizer_state(const Net *net, float *m_out, float *v_out, int *t_out) {
    net->vt->get_opt(net->impl, m_out, v_out, t_out);
}
void net_set_optimizer_state(Net *net, const float *m, const float *v, int t) {
    net->vt->set_opt(net->impl, m, v, t);
}
void net_adam_reset(Net *net) { net->vt->adam_reset(net->impl); }
