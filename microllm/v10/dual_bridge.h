// Clean C ABI bridge between the GPU FP16 Complex Spinor Ridge engine and
// the discrete Exact Copy + TransCopy Counterfactual-Tangent engine.
#pragma once
#include <stdint.h>

typedef struct DualTcCtx DualTcCtx;

// Create context using locked v9 rates (runs/v9/scores/history_united_raw.rates).
// use_transcopy=0 -> v9 g24 exact copy; use_transcopy=1 -> TransCopy-40.
DualTcCtx *dual_tc_create(int use_transcopy);
void       dual_tc_free(DualTcCtx *ctx);

// Fit convex tangent head strictly on validation logits (n_docs x n_steps x 256) and docs.
void dual_tc_fit(DualTcCtx *ctx, const uint8_t *const *docs, int n_docs, int n_steps,
                 const float *val_logits);

// Streaming per-document API (strictly causal: predict before observe!).
void dual_tc_reset_doc(DualTcCtx *ctx);
// Given current byte x_t and incoming neural/ridge logits[256], produces:
//   p_in[256]    = softmax(logits)
//   q_guard[256] = 1-bit BMA-protected combined distribution
//   q_raw[256]   = unprotected tangent distribution
void dual_tc_step(DualTcCtx *ctx, uint8_t x_t, const float logits[256],
                  double p_in[256], double q_guard[256], double q_raw[256]);
// Observe true next byte y = x_{t+1} (strictly after step!).
void dual_tc_observe(DualTcCtx *ctx, int y);
