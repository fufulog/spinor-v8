// One in-flight request. Completion means the other thread has stopped using
// the request and result. No coalescing, lost wakeups or unbounded idle poll.
#pragma once
#include <errno.h>
#include <limits.h>
#include <stdatomic.h>
#include <pthread.h>
#include <sched.h>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdint.h>

typedef struct { _Alignas(64) _Atomic int value; } Pulse10;
_Static_assert(sizeof(_Atomic int)==4,"Linux futex word");
enum { IDLE10=0, JOB10=1, STOP10=2, PARKED10=-1 };
static inline void signal10(Pulse10 *p,int value) {
    if(atomic_exchange_explicit(&p->value,value,memory_order_release)==PARKED10)
        syscall(SYS_futex,&p->value,FUTEX_WAKE_PRIVATE,1,NULL,NULL,0);
}
static inline int wait10(Pulse10 *p) {
    for(int i=0;;i++) {
        int v=atomic_load_explicit(&p->value,memory_order_acquire);
        if(v>0) {
            atomic_store_explicit(&p->value,IDLE10,memory_order_relaxed);
            return v;
        }
        if(i<4096) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
            continue;
        }
        if(v==PARKED10 || atomic_compare_exchange_strong_explicit(
                &p->value,&v,PARKED10,memory_order_relaxed,memory_order_relaxed)) {
            long rc=syscall(SYS_futex,&p->value,FUTEX_WAIT_PRIVATE,PARKED10,NULL,NULL,0);
            if(rc<0 && errno!=EINTR && errno!=EAGAIN)abort();
        }
    }
}
static inline int pin10(int core) {
    if(core<0)return 0;
    if(core>=CPU_SETSIZE)return EINVAL;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core,&set);
    return pthread_setaffinity_np(pthread_self(),sizeof set,&set);
}
