/* Minimal portability layer: threads, mutexes, monotonic clock, keyboard, terminal. */
#ifndef SNAKE_PORT_H
#define SNAKE_PORT_H

#include <stddef.h>

typedef struct PortMutex PortMutex;
typedef struct PortThread PortThread;
typedef void (*PortThreadFn)(void *arg);

PortMutex *port_mutex_create(void);
void port_mutex_destroy(PortMutex *m);
void port_mutex_lock(PortMutex *m);
void port_mutex_unlock(PortMutex *m);

/* Starts the thread immediately. Returns NULL on failure. */
PortThread *port_thread_start(PortThreadFn fn, void *arg);
void port_thread_join(PortThread *t);

/* Monotonic wall clock in seconds. */
double port_now_seconds(void);
void port_sleep_ms(unsigned ms);

/* Non-blocking single key read. Returns character, or -1 when nothing is pending. */
int port_getch(void);

/* Puts the terminal in raw (unbuffered, unechoed) mode; enable=0 restores it. */
void port_terminal_raw(int enable);

/* Alternate screen buffer helpers (no-ops on terminals that ignore them). */
void port_alt_screen(int enable);
void port_cursor_home(void);

/* Set when Ctrl+C was pressed; loops should poll it and exit cleanly. */
extern volatile int port_interrupted;
void port_install_sigint(void);

/* Filesystem helpers. Both return 0 on success. */
int port_mkdir(const char *path);
int port_mkdir_parent(const char *file_path);

#endif /* SNAKE_PORT_H */
