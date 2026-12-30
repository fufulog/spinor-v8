/* Local binary interchange between the GPU scorer and the CPU replay. */
#include <stdint.h>
enum { SEQ = 2048, SCORED = 1024 };
typedef struct {
    uint32_t file_start, window_start;
    float bits[SCORED];
} Row;

// Binary decomposition of the frozen 256-way distribution. Each logit is
// log P(bit=1 | preceding bits) / P(bit=0 | preceding bits), MSB first.
// The next bit must never be used to choose the *current* branch's logit.
typedef struct {
    uint32_t file_start, window_start;
    float logit[SCORED][8];
} PathRow;
enum { TRAIN_WINDOWS = 1024 };
