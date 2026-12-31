# Spinor Loop Transformer (SLT) P0–P1 Implementation, Verification & Shootout Matrix

**Branch:** `feat/slt-p0-moonlight`  
**Spec:** [`evidence/v8/slt_p0_p2_plan.md`](slt_p0_p2_plan.md)  
**Invariants Enforced:** Pure byte-level `V=256` (zero BPE/tokenizers), append-only `ArmKind` enum (`0x53504E31u` checkpoint compatibility), `<= 8 GiB` VRAM budget, zero eval leakage (`blood_train_v6.bin` only), locked `blood_test.bin` evaluation.

---

## 1. Host Algebraic, Finite-Difference Gradcheck & Offline NVRTC PTX Verification

All P0, P1-A, P1-B, and P1-C modules are implemented in C11 + CUDA/NVRTC (`engine_v8.c`, `kernels_v2.cu`, `slt_opt.h`, `slt_p1.h`) and verified via `make -C microllm -f v8/Makefile check-slt-p0 check-slt-p1 check-slt-nvrtc`:

| Stage / Gate | Module / Arm | Verification Metric | Result |
|---|---|---|---|
| **P0 (Tests 1–6)** | `slt_opt.h` / Moonlight Muon | RMS-matched step scaling across `(256,256)`, `(896,256)`, `(256,896)`, `(256,32)`; 10-step `polarex` singular convergence; `W_Q` Soft-Stiefel retraction; `W_3` dead-column floor `0.05` | **PASS (`0` warnings)** |
| **P1-A (Gates A1–A4)** | `v8_12l_naive_gqa`, `v8_12l_chiral_gqa` | Chiral orthogonality `<k_{2d}, k_{2d+1}>_R = 0`, `C^2` Pauli-radius cap `R_max = 4.0`, `2x2` Born–Löwdin `SU(2)` POVM causality + FD gradcheck | **PASS (`max_rel < 2e-3`)** |
| **P1-B (Gates B1–B3)** | `v8_12l_spin_bilin`, `v8_12l_chiral_spin_bilin` | `Spin+(512,1)` single-sphere radius conservation `||z'|| - R_S = 3.81e-06`, `U(1)` equivariance `7.30e-07`, activation-free pure bilinear FFN unit variance (`ratio = 1.0002`), FD gradcheck | **PASS (`max_rel <= 1.24e-3`)** |
| **P1-C (Gates C1–C3)** | `v8_huginn_1_3r4_1` | `Q_cyc in U(32)^H` `polarex` unitarity `3.03e-07`, `R in {1..12}` radius error `6.33e-08`, `U(1)` error `2.40e-07`, full `r_pre=0` FD gradcheck (`2.73e-3`), truncated-BPTT `r_pre in {1,3,5}` live Prelude `L0` anchor gradient (`||g_L0|| >= 4.23`) | **PASS (`max_rel <= 2.73e-3`)** |
| **NVRTC PTX Gate** | `check_slt_nvrtc.py` (`libnvrtc.so.12`) | `src/kernels_v2.cu` (`5.53 MB` PTX), `src/kernels.cu`, `src/stream_kernels.cu` compiled at `compute_80 --use_fast_math`; 100% of `kernels_load()` & `stream_kernels_load()` `.visible .entry` symbols verified | **PASS (`0` warnings)** |

---

## 2. Registered SLT Arm Footprint Summary (`0x53504E31u` Append-Only `ArmKind`)

| Arm Name | `D_c` | `H / H_kv` | `F` | Unique `L` (Eff. Depth) | Exact `n_params` | Key Mechanism |
|---|---:|---:|---:|---:|---:|---|
| `v8_12l_d256_f896_ng65k` | `256` | `8 / 8` | `896` | `12` (`12L`) | `27,504,006` (`27.50M`) | V8 12L baseline + P0 Moonlight Muon |
| `v8_12l_naive_gqa` | `256` | `8 / 4` | `980` | `12` (`12L`) | `27,445,062` (`27.45M`) | P1-A Naive `2:1` GQA (`k_{2d+1}=k_{2d}`) + `SU(2)` POVM |
| `v8_12l_chiral_gqa` | `256` | `8 / 4` | `980` | `12` (`12L`) | `27,445,062` (`27.45M`) | P1-A Chiral `2:1` GQA (`k_{2d+1}=i k_{2d}`) + `SU(2)` POVM |
| `v8_12l_spin_bilin` | `256` | `8 / 8` | `810` | `12` (`12L`) | `27,476,598` (`27.48M`) | P1-B `Spin+(512,1)` Möbius + Pure Bilinear FFN (`W_lin`) |
| `v8_12l_chiral_spin_bilin` | `256` | `8 / 4` | `892` | `12` (`12L`) | `27,383,718` (`27.38M`) | Combined P1-A Chiral `2:1` GQA + P1-B Spin-Bilinear |
| `v8_huginn_1_3r4_1` | `256` | `8 / 8` | `810` | `5` (`14L @ R=4`) | `14,026,486` (`14.03M`) | P1-C `1L` Prelude + `3L x R` Core + `1L` Coda + Zeeman Anchor + `Q_cyc` |

*(Pass `--big` with `--arm v8_huginn_1_3r4_1` for the `D_c=384, H=12, F=1056` iso-parameter `~27.5M` looped configuration.)*

---

## 3. Turnkey GPU Execution Command (Phases 1–3)

On the GPU host (with `microllm/data/blood_train_v6.bin`, `blood_val.bin`, and `blood_test.bin` present), run:

```bash
git checkout feat/slt-p0-moonlight && git pull
./microllm/v8/run_slt_shootout.sh
```

The runner executes:
1. **Phase 1:** Host `check-slt-p0` + `check-slt-p1` and live GPU `./microllm/runs/v8/build/engine_v8 verify` across all 6 arms (`CausalErr == 0`, `MaxGradErr < 0.009`, `Finite1024 == True`).
2. **Phase 2 (`P0` & `P1-A`, 800 steps = `13.11M` bytes, `seed=80, B=4, GA=4, T=1024, --fp16 --opt muon --sched wsd --lr 3e-3 --eval-test`):**
   - `P0-ctrl` (`--legacy-muon --muon-lr 3e-2`), `P0-c35`, `P0-c45`, `P0-c625` -> auto-picks `BEST_CRMS` -> runs `P0-full` (`--w3-floor 0.05 --wq-stiefel 0.002`).
   - Runs `audit_spectral_clue3.py` on every checkpoint (`W_Q, W_K, W_3, W_ng` participation `r_eff` + `W_3` dead-column count).
   - Runs `P1A-naive` vs. `P1A-chiral`.
3. **Phase 3 (`P1-B` & `P1-C`):**
   - Runs `P1B-spin-bilin`, `P1AB-chiral-spin-bilin`, and `P1C-huginn` (including automatic `R_eval in {1,2,3,4,6,8}` validation and `R_eval in {2,4,6,8}` locked `blood_test.bin` test-time compute scaling curve).
   - Logs all JSONL records, checkpoints, samples, and spectral audits under `evidence/v8/runs/slt_shootout/`.

---

## 4. GPU Shootout Results Table (Auto-Populated from `evidence/v8/runs/slt_shootout/`)

| Run Tag | Arm | Flags | `val_bpb` (`1K`) | `test_bpb` (`1K`) | `test_4T_tail` (`4K`) | Coda `W_3 r_eff` | `W_3` Dead Cols | `tok/s` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `P0-ctrl` | `v8_12l_d256_f896_ng65k` | `--legacy-muon --muon-lr 3e-2` | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P0-c35` | `v8_12l_d256_f896_ng65k` | `--muon-c-rms 0.35` | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P0-c45` | `v8_12l_d256_f896_ng65k` | `--muon-c-rms 0.45` | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P0-c625` | `v8_12l_d256_f896_ng65k` | `--muon-c-rms 0.625` | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P0-full` | `v8_12l_d256_f896_ng65k` | `best c_rms + --w3-floor 0.05 --wq-stiefel 0.002` | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P1A-naive` | `v8_12l_naive_gqa` | `P0-full opts` (`F=980`) | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P1A-chiral` | `v8_12l_chiral_gqa` | `P0-full opts` (`F=980`) | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P1B-spin-bilin` | `v8_12l_spin_bilin` | `P0-full opts` (`F=810`) | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P1AB-chiral-spin-bilin` | `v8_12l_chiral_spin_bilin` | `P0-full opts` (`F=892`) | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
| `P1C-huginn` | `v8_huginn_1_3r4_1` | `P0-full opts` (`R_eval=1..8`) | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* | *pending GPU* |
