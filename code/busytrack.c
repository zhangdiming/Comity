#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MAX_PIDS 16
#define J_HIST 24
#define PHI_HIST 16

typedef struct {
    int pid;
    double t0;
    double P;
    double J_ann;
    int fd;
    volatile double *mm;
    double active_s0;
    int has_active;
    double phi;
    double phi_hist[PHI_HIST];
    int phi_len;
    int phi_pos;
    double j_live;
    int has_j;
    double j_hist[J_HIST];
    int j_len;
    int j_pos;
} Entry;

typedef struct {
    pthread_t th;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    int stop;
    int active;
    int pll_on;
    int j_adapt;
    int poll_us;
    int n_entries;
    Entry entries[MAX_PIDS];
    unsigned long pll_updates;
    double pll_max_abs;
    double cpu_ms;
} Tracker;

static double mono_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static double thread_cpu_ms(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0.0;
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static void close_entry_map(Entry *e) {
    if (e->mm && e->mm != MAP_FAILED) {
        munmap((void *)e->mm, 8);
        e->mm = NULL;
    }
    if (e->fd >= 0) {
        close(e->fd);
        e->fd = -1;
    }
}

static void try_open_map(Entry *e) {
    if (e->mm != NULL) return;
    char path[128];
    snprintf(path, sizeof(path), "/dev/shm/eabusy_%d", e->pid);
    int fd = open(path, O_RDONLY);
    if (fd < 0) return;
    void *m = mmap(NULL, 8, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        close(fd);
        return;
    }
    e->fd = fd;
    e->mm = (volatile double *)m;
}

static void step_locked(Tracker *tr) {
    double now = mono_now();
    for (int i = 0; i < tr->n_entries; i++) {
        Entry *e = &tr->entries[i];
        if (!e->mm) try_open_map(e);
        if (!e->mm) continue;
        double v = *(e->mm);
        if (v > 0.0) {
            if (!e->has_active || e->active_s0 != v) {
                e->active_s0 = v;
                e->has_active = 1;
                if (tr->pll_on && e->P > 0.0) {
                    double ref = e->t0 + e->phi;
                    double err = (v - ref) - round((v - ref) / e->P) * e->P;
                    double unwrapped = e->phi + err;
                    e->phi_hist[e->phi_pos] = unwrapped;
                    e->phi_pos = (e->phi_pos + 1) % PHI_HIST;
                    if (e->phi_len < PHI_HIST) e->phi_len++;
                    double tmp[PHI_HIST];
                    memcpy(tmp, e->phi_hist, sizeof(double) * (size_t)e->phi_len);
                    qsort(tmp, (size_t)e->phi_len, sizeof(double), cmp_dbl);
                    int idx = e->phi_len / 5;
                    if (idx < 0) idx = 0;
                    if (idx >= e->phi_len) idx = e->phi_len - 1;
                    e->phi = tmp[idx];
                    tr->pll_updates++;
                    double a = fabs(e->phi);
                    if (a > tr->pll_max_abs) tr->pll_max_abs = a;
                }
            }
        } else if (e->has_active) {
            double dur = now - e->active_s0;
            e->has_active = 0;
            if (tr->j_adapt && dur >= 2e-4 && dur <= 1.5 * e->P) {
                e->j_hist[e->j_pos] = dur;
                e->j_pos = (e->j_pos + 1) % J_HIST;
                if (e->j_len < J_HIST) e->j_len++;
                if (e->j_len >= 4) {
                    double tmp[J_HIST];
                    memcpy(tmp, e->j_hist, sizeof(double) * (size_t)e->j_len);
                    qsort(tmp, (size_t)e->j_len, sizeof(double), cmp_dbl);
                    int idx = e->j_len / 4;
                    if (idx < 0) idx = 0;
                    if (idx >= e->j_len) idx = e->j_len - 1;
                    e->j_live = tmp[idx];
                    e->has_j = 1;
                }
            }
        }
    }
    tr->cpu_ms = thread_cpu_ms();
}

static void *track_thread(void *arg) {
    Tracker *tr = (Tracker *)arg;
    pthread_mutex_lock(&tr->mu);
    while (!tr->stop) {
        int want = tr->active && (tr->pll_on || tr->j_adapt) && tr->n_entries > 0;
        if (!want) {
            tr->cpu_ms = thread_cpu_ms();
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 50000000L;
            if (ts.tv_nsec >= 1000000000L) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1000000000L;
            }
            pthread_cond_timedwait(&tr->cv, &tr->mu, &ts);
            continue;
        }
        step_locked(tr);
        int us = tr->poll_us > 50 ? tr->poll_us : 500;
        pthread_mutex_unlock(&tr->mu);
        usleep((useconds_t)us);
        pthread_mutex_lock(&tr->mu);
    }
    tr->cpu_ms = thread_cpu_ms();
    pthread_mutex_unlock(&tr->mu);
    return NULL;
}

void *bt_start(int poll_us) {
    Tracker *tr = (Tracker *)calloc(1, sizeof(Tracker));
    if (!tr) return NULL;
    pthread_mutex_init(&tr->mu, NULL);
    pthread_cond_init(&tr->cv, NULL);
    tr->poll_us = poll_us > 0 ? poll_us : 500;
    for (int i = 0; i < MAX_PIDS; i++) tr->entries[i].fd = -1;
    pthread_create(&tr->th, NULL, track_thread, tr);
    return tr;
}

void bt_set_active(void *h, int active) {
    Tracker *tr = (Tracker *)h;
    if (!tr) return;
    pthread_mutex_lock(&tr->mu);
    int prev = tr->active;
    tr->active = active ? 1 : 0;
    if (tr->active && !prev) {

        for (int i = 0; i < tr->n_entries; i++) tr->entries[i].has_active = 0;
        pthread_cond_signal(&tr->cv);
    }
    pthread_mutex_unlock(&tr->mu);
}

void bt_sync_pids(void *h, int n, const int *pids, const double *t0s, const double *Ps,
                  const double *Js, int pll_on, int j_adapt) {
    Tracker *tr = (Tracker *)h;
    if (!tr) return;
    if (n > MAX_PIDS) n = MAX_PIDS;
    pthread_mutex_lock(&tr->mu);
    tr->pll_on = pll_on ? 1 : 0;
    tr->j_adapt = j_adapt ? 1 : 0;

    Entry next[MAX_PIDS];
    int next_n = 0;
    int kept[MAX_PIDS];
    memset(kept, 0, sizeof(kept));

    for (int i = 0; i < n; i++) {
        int found = -1;
        for (int j = 0; j < tr->n_entries; j++) {
            if (tr->entries[j].pid == pids[i]) {
                found = j;
                break;
            }
        }
        if (found >= 0) {
            kept[found] = 1;
            Entry e = tr->entries[found];
            if (e.t0 != t0s[i] || e.P != Ps[i]) {
                e.t0 = t0s[i];
                e.P = Ps[i];
                e.J_ann = Js[i];
                e.phi = 0.0;
                e.phi_len = 0;
                e.phi_pos = 0;
                e.has_active = 0;
            } else {
                e.J_ann = Js[i];
            }
            next[next_n++] = e;
        } else {
            Entry e;
            memset(&e, 0, sizeof(e));
            e.pid = pids[i];
            e.t0 = t0s[i];
            e.P = Ps[i];
            e.J_ann = Js[i];
            e.fd = -1;
            try_open_map(&e);
            next[next_n++] = e;
        }
    }
    for (int j = 0; j < tr->n_entries; j++) {
        if (!kept[j]) close_entry_map(&tr->entries[j]);
    }
    memcpy(tr->entries, next, sizeof(Entry) * (size_t)next_n);
    tr->n_entries = next_n;
    if (tr->active && next_n > 0) pthread_cond_signal(&tr->cv);
    pthread_mutex_unlock(&tr->mu);
}

void bt_reset(void *h) {
    Tracker *tr = (Tracker *)h;
    if (!tr) return;
    pthread_mutex_lock(&tr->mu);
    for (int i = 0; i < tr->n_entries; i++) {
        Entry *e = &tr->entries[i];
        e->phi = 0.0;
        e->phi_len = 0;
        e->phi_pos = 0;
        e->j_live = 0.0;
        e->has_j = 0;
        e->j_len = 0;
        e->j_pos = 0;
        e->has_active = 0;
    }
    tr->pll_updates = 0;
    tr->pll_max_abs = 0.0;
    pthread_mutex_unlock(&tr->mu);
}

int bt_snapshot(void *h, int max_n, int *out_pids, double *out_phi, double *out_jlive,
                int *out_has_j, unsigned long *out_updates, double *out_max_abs, double *out_cpu_ms) {
    Tracker *tr = (Tracker *)h;
    if (!tr) return 0;
    pthread_mutex_lock(&tr->mu);
    int n = tr->n_entries < max_n ? tr->n_entries : max_n;
    for (int i = 0; i < n; i++) {
        out_pids[i] = tr->entries[i].pid;
        out_phi[i] = tr->entries[i].phi;
        out_jlive[i] = tr->entries[i].j_live;
        out_has_j[i] = tr->entries[i].has_j;
    }
    if (out_updates) *out_updates = tr->pll_updates;
    if (out_max_abs) *out_max_abs = tr->pll_max_abs;
    if (out_cpu_ms) *out_cpu_ms = tr->cpu_ms;
    pthread_mutex_unlock(&tr->mu);
    return n;
}

void bt_stop(void *h) {
    Tracker *tr = (Tracker *)h;
    if (!tr) return;
    pthread_mutex_lock(&tr->mu);
    tr->stop = 1;
    pthread_cond_broadcast(&tr->cv);
    pthread_mutex_unlock(&tr->mu);
    pthread_join(tr->th, NULL);
    for (int i = 0; i < tr->n_entries; i++) close_entry_map(&tr->entries[i]);
    pthread_cond_destroy(&tr->cv);
    pthread_mutex_destroy(&tr->mu);
    free(tr);
}
