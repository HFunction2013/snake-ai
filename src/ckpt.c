#include "ckpt.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#define CKPT_MAGIC "SNKAIC1"
#define CKPT_FORMAT_VERSION 1

typedef struct {
    char magic[8]; /* "SNKAIC1\0" */
    int32_t version;
    int32_t config_size;
    int32_t state_dim;
    int32_t hidden;
    int32_t action_count;
    int32_t param_count;
    int32_t has_replay;
    int32_t replay_capacity;
    int64_t env_steps;
    int64_t updates;
    int64_t episodes;
    int32_t best_score;
    float best_avg10;
    float epsilon;
    uint32_t seed;
    int32_t adam_t;
    int32_t reserved[3];
} DiskHeader;

static int write_bytes(FILE *f, const void *p, size_t n) { return fwrite(p, 1, n, f) == n; }
static int read_bytes(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }

static int write_floats(FILE *f, const float *v, size_t n) {
    return fwrite(v, sizeof(float), n, f) == n;
}
static int read_floats(FILE *f, float *v, size_t n) {
    return fread(v, sizeof(float), n, f) == n;
}

static int replace_file(const char *tmp, const char *dst) {
#ifdef _WIN32
    return MoveFileExA(tmp, dst, MOVEFILE_REPLACE_EXISTING) ? 0 : -1;
#else
    return rename(tmp, dst);
#endif
}

int ckpt_save(const char *path, const Config *cfg, DQN *dqn, const Replay *replay, const Stats *st,
              int include_replay, char *err, size_t err_len) {
    char tmp[SNAKE_PATH_MAX + 8];
    if ((int)strlen(path) + 5 >= (int)(sizeof(tmp))) {
        if (err) snprintf(err, err_len, "checkpoint path too long");
        return -1;
    }
    snprintf(tmp, sizeof(tmp), "%s.tmp", path);

    FILE *f = fopen(tmp, "wb");
    if (!f) {
        if (err) snprintf(err, err_len, "cannot open %s for writing", tmp);
        return -1;
    }

    int nparams = net_param_count(dqn_online(dqn));
    float *params = (float *)malloc(sizeof(float) * (size_t)nparams);
    float *target_params = (float *)malloc(sizeof(float) * (size_t)nparams);
    float *m = (float *)malloc(sizeof(float) * (size_t)nparams);
    float *v = (float *)malloc(sizeof(float) * (size_t)nparams);
    int adam_t = 0;
    int ok = params && target_params && m && v;
    if (ok) {
        net_get_params(dqn_online(dqn), params);
        net_get_params(dqn_target(dqn), target_params);
        net_get_optimizer_state(dqn_online(dqn), m, v, &adam_t);
    } else if (err) {
        snprintf(err, err_len, "out of memory");
    }

    DiskHeader h;
    memset(&h, 0, sizeof(h));
    memcpy(h.magic, CKPT_MAGIC, 8);
    h.version = CKPT_FORMAT_VERSION;
    h.config_size = (int32_t)sizeof(Config);
    h.state_dim = net_in_dim(dqn_online(dqn));
    h.hidden = net_hidden(dqn_online(dqn));
    h.action_count = net_out_dim(dqn_online(dqn));
    h.param_count = nparams;
    h.has_replay = (include_replay && replay) ? 1 : 0;
    h.replay_capacity = (include_replay && replay) ? replay->capacity : 0;
    h.env_steps = st->env_steps;
    h.updates = st->updates;
    h.episodes = st->episodes;
    h.best_score = st->best_score;
    h.best_avg10 = st->best_avg10;
    h.epsilon = st->epsilon;
    h.seed = cfg->seed;
    h.adam_t = adam_t;

    if (ok) {
        /* Strict layout order; ckpt_load relies on it. */
        ok = write_bytes(f, &h, sizeof(h)) && write_bytes(f, cfg, sizeof(*cfg)) &&
             write_floats(f, params, (size_t)nparams) &&
             write_floats(f, target_params, (size_t)nparams) && write_floats(f, m, (size_t)nparams) &&
             write_floats(f, v, (size_t)nparams);
    }
    if (!ok) {
        if (err) snprintf(err, err_len, "failed writing checkpoint data");
        free(params);
        free(target_params);
        free(m);
        free(v);
        fclose(f);
        remove(tmp);
        return -1;
    }
    free(params);
    free(target_params);
    free(m);
    free(v);

    if (h.has_replay) {
        ok = write_bytes(f, &replay->count, sizeof(int));
        ok = ok && write_bytes(f, &replay->pos, sizeof(int));
        ok = ok && write_bytes(f, &replay->pushed, sizeof(unsigned long long));
        size_t n = (size_t)replay->capacity * (size_t)replay->state_dim;
        ok = ok && write_floats(f, replay->states, n);
        ok = ok && write_floats(f, replay->next_states, n);
        ok = ok && write_floats(f, replay->rewards, (size_t)replay->capacity);
        ok = ok && write_bytes(f, replay->actions, (size_t)replay->capacity);
        ok = ok && write_bytes(f, replay->dones, (size_t)replay->capacity);
        if (!ok) {
            if (err) snprintf(err, err_len, "failed writing replay buffer");
            fclose(f);
            remove(tmp);
            return -1;
        }
    }

    fclose(f);
    if (replace_file(tmp, path) != 0) {
        if (err) snprintf(err, err_len, "cannot move %s into place", tmp);
        remove(tmp);
        return -1;
    }
    return 0;
}

int ckpt_check_shape(const CkptMeta *meta, DQN *dqn, char *err, size_t err_len) {
    if (meta->state_dim != net_in_dim(dqn_online(dqn)) ||
        meta->hidden != net_hidden(dqn_online(dqn)) ||
        meta->action_count != net_out_dim(dqn_online(dqn)) ||
        meta->param_count != net_param_count(dqn_online(dqn))) {
        if (err) snprintf(err, err_len, "checkpoint shape mismatch (stored %d-%d-%d)",
                          meta->state_dim, meta->hidden, meta->action_count);
        return -1;
    }
    return 0;
}

int ckpt_peek(const char *path, Config *cfg, CkptMeta *meta, char *err, size_t err_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err) snprintf(err, err_len, "cannot open %s", path);
        return -1;
    }
    DiskHeader h;
    memset(&h, 0, sizeof(h));
    if (!read_bytes(f, &h, sizeof(h))) {
        if (err) snprintf(err, err_len, "%s is not a snake-ai checkpoint", path);
        fclose(f);
        return -1;
    }
    if (memcmp(h.magic, CKPT_MAGIC, 7) != 0 || h.version != CKPT_FORMAT_VERSION ||
        h.config_size != (int32_t)sizeof(Config)) {
        if (err)
            snprintf(err, err_len,
                     "%s has an incompatible layout (version %d, config %d bytes, expected %d)",
                     path, (int)h.version, (int)h.config_size, (int)sizeof(Config));
        fclose(f);
        return -1;
    }
    if (!read_bytes(f, cfg, sizeof(*cfg))) {
        if (err) snprintf(err, err_len, "truncated config in %s", path);
        fclose(f);
        return -1;
    }
    if (meta) {
        meta->version = h.version;
        meta->state_dim = h.state_dim;
        meta->hidden = h.hidden;
        meta->action_count = h.action_count;
        meta->param_count = h.param_count;
        meta->has_replay = h.has_replay;
        meta->replay_capacity = h.replay_capacity;
        meta->env_steps = h.env_steps;
        meta->updates = h.updates;
        meta->episodes = h.episodes;
        meta->best_score = h.best_score;
        meta->best_avg10 = h.best_avg10;
        meta->epsilon = h.epsilon;
        meta->seed = h.seed;
        meta->adam_t = h.adam_t;
    }
    fclose(f);
    return 0;
}

int ckpt_load(const char *path, DQN *dqn, Replay *replay, Stats *st, int load_replay, char *err,
              size_t err_len) {
    Config cfg;
    CkptMeta meta;
    if (ckpt_peek(path, &cfg, &meta, err, err_len) != 0) return -1;
    if (ckpt_check_shape(&meta, dqn, err, err_len) != 0) return -1;
    (void)cfg;

    FILE *f = fopen(path, "rb");
    if (!f) {
        if (err) snprintf(err, err_len, "cannot open %s", path);
        return -1;
    }
    long int offset = (long)(sizeof(DiskHeader) + sizeof(Config));
    fseek(f, offset, SEEK_SET);

    int nparams = net_param_count(dqn_online(dqn));
    float *buf = (float *)malloc(sizeof(float) * (size_t)nparams);
    float *m = (float *)malloc(sizeof(float) * (size_t)nparams);
    float *v = (float *)malloc(sizeof(float) * (size_t)nparams);
    if (!buf || !m || !v) {
        if (err) snprintf(err, err_len, "out of memory");
        free(buf);
        free(m);
        free(v);
        fclose(f);
        return -1;
    }

    int ok = read_floats(f, buf, (size_t)nparams);
    if (ok) net_set_params(dqn_online(dqn), buf);
    ok = ok && read_floats(f, buf, (size_t)nparams);
    if (ok) net_set_params(dqn_target(dqn), buf);
    ok = ok && read_floats(f, m, (size_t)nparams);
    ok = ok && read_floats(f, v, (size_t)nparams);
    if (ok) net_set_optimizer_state(dqn_online(dqn), m, v, meta.adam_t);
    free(buf);
    free(m);
    free(v);
    if (!ok) {
        if (err) snprintf(err, err_len, "truncated weights in %s", path);
        fclose(f);
        return -1;
    }

    if (st) {
        st->env_steps = meta.env_steps;
        st->updates = meta.updates;
        st->episodes = meta.episodes;
        st->best_score = meta.best_score;
        st->best_avg10 = meta.best_avg10;
        st->epsilon = meta.epsilon;
        st->rng_state = 0;
    }

    if (load_replay && replay && meta.has_replay) {
        int count = 0, pos = 0;
        unsigned long long pushed = 0;
        ok = read_bytes(f, &count, sizeof(int));
        ok = ok && read_bytes(f, &pos, sizeof(int));
        ok = ok && read_bytes(f, &pushed, sizeof(unsigned long long));
        if (ok && count <= replay->capacity && pos >= 0 && pos < replay->capacity) {
            size_t n = (size_t)replay->capacity * (size_t)replay->state_dim;
            ok = read_floats(f, replay->states, n);
            ok = ok && read_floats(f, replay->next_states, n);
            ok = ok && read_floats(f, replay->rewards, (size_t)replay->capacity);
            ok = ok && read_bytes(f, replay->actions, (size_t)replay->capacity);
            ok = ok && read_bytes(f, replay->dones, (size_t)replay->capacity);
            replay->count = count;
            replay->pos = pos;
            replay->pushed = pushed;
        } else {
            ok = 0;
        }
        if (!ok) {
            /* Weights are still usable; the caller can continue with an empty buffer. */
            replay_clear(replay);
            if (err)
                snprintf(err, err_len,
                         "replay buffer in %s is incompatible with --buffer %d; starting empty",
                         path, replay->capacity);
        }
    }

    fclose(f);
    return 0;
}
