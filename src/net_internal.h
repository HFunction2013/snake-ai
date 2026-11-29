#ifndef SNAKE_NET_INTERNAL_H
#define SNAKE_NET_INTERNAL_H

#include "net.h"

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NetVTable {
    void (*destroy)(void *impl);
    void (*forward)(void *impl, const float *x, float *q);
    void (*forward_batch)(void *impl, const float *xs, int batch, float *q);
    void (*copy)(void *dst, void *src);
    void (*train_batch)(void *impl, const float *states, const int *actions,
                        const float *targets, int batch, float lr, float huber_delta);
    void (*get_params)(void *impl, float *out);
    void (*set_params)(void *impl, const float *in);
    void (*get_grads)(void *impl, float *out);
    void (*get_opt)(void *impl, float *m_out, float *v_out, int *t_out);
    void (*set_opt)(void *impl, const float *m, const float *v, int t);
    void (*adam_reset)(void *impl);
} NetVTable;

struct Net {
    const NetVTable *vt;
    void *impl;
    int in_dim;
    int hidden;
    int out_dim;
    NetDevice device;
    const char *device_name;
};

/* Host-side initialisation, shared by both backends so weights start identical. */
void net_host_init_params(int in_dim, int hidden, int out_dim, unsigned seed, float *params);
int net_param_count_for(int in_dim, int hidden, int out_dim);

void *net_cpu_create(int in_dim, int hidden, int out_dim, unsigned seed, char *err, size_t err_len);
extern const NetVTable net_cpu_vtable;

#ifdef SNAKE_CUDA
void *net_cuda_create(int in_dim, int hidden, int out_dim, unsigned seed, char *err, size_t err_len);
extern const NetVTable net_cuda_vtable;
#endif

#ifdef __cplusplus
}
#endif

#endif /* SNAKE_NET_INTERNAL_H */
