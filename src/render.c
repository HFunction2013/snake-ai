#include "render.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COL_RESET "\x1b[0m"
#define COL_HEAD "\x1b[1;32m"
#define COL_BODY "\x1b[32m"
#define COL_FOOD "\x1b[1;31m"
#define COL_BORDER "\x1b[90m"

void render_init(Renderer *r, int width, int height, int color) {
    memset(r, 0, sizeof(*r));
    r->width = width;
    r->height = height;
    r->color = color;
    r->cap = (size_t)(width * 16 + 8) * (size_t)(height + 3) + 256;
    r->buf = (char *)calloc(r->cap, 1);
    if (!r->buf) r->cap = 0;
}

void render_free(Renderer *r) {
    free(r->buf);
    r->buf = NULL;
    r->cap = 0;
}

static void put(Renderer *r, size_t *pos, const char *fmt, ...) {
    va_list ap;
    if (*pos + 1 >= r->cap) return;
    va_start(ap, fmt);
    int n = vsnprintf(r->buf + *pos, r->cap - *pos, fmt, ap);
    va_end(ap);
    if (n > 0) *pos += (size_t)n;
    if (*pos >= r->cap) *pos = r->cap - 1;
}

const char *render_frame(Renderer *r, const Env *env, const char *hud) {
    if (!r->buf) return "";
    size_t pos = 0;
    int w = env->cfg.width;
    int h = env->cfg.height;

    if (hud) put(r, &pos, "%s\n", hud);

    /* Top border. */
    if (r->color) put(r, &pos, COL_BORDER "+");
    else put(r, &pos, "+");
    for (int x = 0; x < w; x++) put(r, &pos, "-");
    if (r->color) put(r, &pos, "+" COL_RESET "\n");
    else put(r, &pos, "+\n");

    for (int y = 0; y < h; y++) {
        if (r->color) put(r, &pos, COL_BORDER "|" COL_RESET);
        else put(r, &pos, "|");
        for (int x = 0; x < w; x++) {
            char ch = ' ';
            int is_head = (env->cells[0].x == x && env->cells[0].y == y);
            int is_body = 0;
            if (!is_head) {
                for (int i = 1; i < env->len; i++) {
                    if (env->cells[i].x == x && env->cells[i].y == y) {
                        is_body = 1;
                        break;
                    }
                }
            }
            int is_food = (env->food.x == x && env->food.y == y);

            if (is_head) {
                ch = '@';
                if (r->color) put(r, &pos, COL_HEAD);
            } else if (is_body) {
                ch = 'o';
                if (r->color) put(r, &pos, COL_BODY);
            } else if (is_food) {
                ch = '*';
                if (r->color) put(r, &pos, COL_FOOD);
            }
            put(r, &pos, "%c", ch);
            if (r->color && (is_head || is_body || is_food)) put(r, &pos, COL_RESET);
        }
        if (r->color) put(r, &pos, COL_BORDER "|" COL_RESET "\n");
        else put(r, &pos, "|\n");
    }

    if (r->color) put(r, &pos, COL_BORDER "+");
    else put(r, &pos, "+");
    for (int x = 0; x < w; x++) put(r, &pos, "-");
    if (r->color) put(r, &pos, "+" COL_RESET "\n");
    else put(r, &pos, "+\n");

    return r->buf;
}

void render_flush(const Renderer *r) {
    if (!r->buf) return;
    fputs("\x1b[H", stdout);
    fputs(r->buf, stdout);
    fflush(stdout);
}
