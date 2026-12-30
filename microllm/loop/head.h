#ifndef LOOP_HEAD_H
#define LOOP_HEAD_H
// Flat real-imaginary pairs copied from one M3 memory head.
typedef struct {
    float initial[32][32][2],rotor[16][2][2][2],gate[64];
    float keys[64][32][2],values[64][32][2],queries[64][32][2],outputs[64][32][2];
} HeadExample;
void check_head(const HeadExample *h,double *coeff_error,double *output_error,double *gpu_error);
#endif
