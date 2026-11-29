/* Deep Q-network backend: one hidden-layer pair MLP, CPU or CUDA.
 *
 * Both backends expose the same opaque handle so the rest of the code never
 * has to know which device is in use. Parameter layout is shared:
 *   w1 [hidden][in], b1 [hidden], w2 [hidden][hidden], b2 [hidden],
 *   w3 [out][hidden], b3 [out]
 */
#ifndef SNAKE_NET_H
#define SNAKE_NET_H

#include <stddef.h>

typedef enum { NET_DEVICE_CPU = 0, NET_DEVICE_CUDA = 1 } NetDevice;

typedef struct Net Net;

Net *net_create(NetDevice device, int in_dim, int hidden, int out_dim, unsigned seed,
                char *err, size_t err_len);
void net_destroy(Net *net);

int net_in_dim(const Net *net);
int net_hidden(const Net *net);
int net_out_dim(const Net *net);
int net_param_count(const Net *net);
const char *net_device_name(const Net *net);

/* Single observation forward pass. */
void net_forward(Net *net, const float *x, float *q);
/* Batch forward pass, xs is [batch][in_dim], q is [batch][out_dim]. */
void net_forward_batch(Net *net, const float *xs, int batch, float *q);
/* dst = src (architecture must match). */
void net_copy(Net *dst, const Net *src);
/* One Adam step on a batch of (state, action, target) tuples. */
void net_train_batch(Net *net, const float *states, const int *actions,
                     const float *targets, int batch, float lr, float huber_delta);

void net_get_params(const Net *net, float *out);
void net_set_params(Net *net, const float *in);
/* Last computed gradients, summed over the batch (Adam divides by batch size). */
void net_get_grads(const Net *net, float *out);
void net_get_optimizer_state(const Net *net, float *m_out, float *v_out, int *t_out);
void net_set_optimizer_state(Net *net, const float *m, const float *v, int t);
void net_adam_reset(Net *net);

/* Huber-clipped TD error. delta <= 0 means plain squared error. */
static inline float net_td_grad(float pred, float target, float delta) {
    float e = pred - target;
    if (delta > 0.0f) {
        if (e > delta) e = delta;
        else if (e < -delta) e = -delta;
    }
    return e;
}

#endif /* SNAKE_NET_H */
