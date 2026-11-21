#ifndef NODAL_PLATFORM_CLOCK_H
#define NODAL_PLATFORM_CLOCK_H

#include <stdbool.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

typedef LARGE_INTEGER nodal_timestamp_t;

static inline bool nodal_clock_now(nodal_timestamp_t *value) {
    return QueryPerformanceCounter(value) != 0;
}

static inline double nodal_clock_elapsed(nodal_timestamp_t start, nodal_timestamp_t end) {
    LARGE_INTEGER frequency;
    if (!QueryPerformanceFrequency(&frequency) || frequency.QuadPart <= 0) {
        return -1.0;
    }
    return (double)(end.QuadPart - start.QuadPart) / (double)frequency.QuadPart;
}
#else
#include <time.h>

typedef struct timespec nodal_timestamp_t;

static inline bool nodal_clock_now(nodal_timestamp_t *value) {
    return clock_gettime(CLOCK_MONOTONIC, value) == 0;
}

static inline double nodal_clock_elapsed(nodal_timestamp_t start, nodal_timestamp_t end) {
    return (double)(end.tv_sec - start.tv_sec) + 1e-9 * (double)(end.tv_nsec - start.tv_nsec);
}
#endif

#endif
