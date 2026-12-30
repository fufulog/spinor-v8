// Minimal POSIX shim for legacy v9 headers that call omp_get_wtime() when
// compiled with ftlc (static C11 compiler without libgomp).
#pragma once
#ifndef _OPENMP
#include <time.h>
static inline double omp_get_wtime(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif
