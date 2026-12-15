#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define BUF_BYTES (16UL * 1024UL * 1024UL)

static volatile sig_atomic_t g_stop = 0;
static atomic_ullong g_bytes = 0;

static void on_sig(int s) { (void)s; g_stop = 1; }

static double mono_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void *worker(void *arg) {
    (void)arg;
    char *src = (char *)aligned_alloc(64, BUF_BYTES);
    char *dst = (char *)aligned_alloc(64, BUF_BYTES);
    if (!src || !dst) return NULL;
    memset(src, 0x5A, BUF_BYTES);
    memset(dst, 0xA5, BUF_BYTES);
    while (!g_stop) {
        memcpy(dst, src, BUF_BYTES);

        atomic_fetch_add_explicit(&g_bytes, 2ULL * BUF_BYTES, memory_order_relaxed);
        char *t = src; src = dst; dst = t;
    }
    free(src);
    free(dst);
    return NULL;
}

int main(int argc, char **argv) {
    int nt = (argc > 1) ? atoi(argv[1]) : 4;
    if (nt < 1) nt = 1;
    if (nt > 8) nt = 8;
    signal(SIGTERM, on_sig);
    signal(SIGINT, on_sig);

    pthread_t th[8];
    for (int i = 0; i < nt; i++) pthread_create(&th[i], NULL, worker, NULL);

    double t_prev = mono_now();
    unsigned long long b_prev = 0;
    while (!g_stop) {
        usleep(250000);
        double t_now = mono_now();
        unsigned long long b_now = atomic_load_explicit(&g_bytes, memory_order_relaxed);
        double dt = t_now - t_prev;
        if (dt > 0.05) {
            double gbps = (double)(b_now - b_prev) / (dt * 1e9);
            FILE *f = fopen("/dev/shm/eamemhog.tmp", "w");
            if (f) {
                fprintf(f, "%.4f %.4f\n", t_now, gbps);
                fclose(f);
                rename("/dev/shm/eamemhog.tmp", "/dev/shm/eamemhog");
            }
            t_prev = t_now;
            b_prev = b_now;
        }
    }
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    return 0;
}
