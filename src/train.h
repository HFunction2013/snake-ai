/* Parallel DQN training driver. */
#ifndef SNAKE_TRAIN_H
#define SNAKE_TRAIN_H

#include "config.h"

/* Runs training until the episode limit or the checkpoint is reached.
 * Returns 0 on success, -1 on a fatal error. */
int train_run(Config *cfg);

#endif /* SNAKE_TRAIN_H */
