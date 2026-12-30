static inline void lin_fwd(const float *wr, const float *wi, const float *xr, const float *xi, float *yr, float *yi, int O, int I) {
    for (int o = 0; o < O; o++) {
        const float *wrr = wr + o*I, *wii = wi + o*I; float sr = 0, si = 0;
        for (int i = 0; i < I; i++) { sr += wrr[i]*xr[i] - wii[i]*xi[i]; si += wrr[i]*xi[i] + wii[i]*xr[i]; }
        yr[o] = sr; yi[o] = si;
    }
}
