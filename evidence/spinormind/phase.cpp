// Stand-alone stress test, compiled against the pinned upstream checkout.
// The upstream lookup ranks by real cosine, while SpinorBank ranks equal-
// priority keys by the magnitude of their complex inner product.
#define main spinormind_entry
#include <emulator/spinor_infer_v5.cpp>
#undef main
#include <array>
#include <cassert>
#include <numbers>
using Key = std::array<float, 64>; // real[32], imaginary[32]
constexpr int N = 1024, tables = 8, bits = 8;

static float power(const Key &x, const Key &q) {
    float r = 0, i = 0;
    for (int j = 0; j < 32; j++) {
        r += x[j] * q[j] + x[j + 32] * q[j + 32];
        i += x[j] * q[j + 32] - x[j + 32] * q[j];
    }
    return r * r + i * i;
}

struct Address {
    int bucket, alt;
};

int main() {
    std::mt19937 rng(947);
    std::normal_distribution<float> nd;
    auto unit = [&]() {
        Key k;
        float ss = 0;
        for (auto &a : k) {
            a = nd(rng);
            ss += a * a;
        }
        for (auto &a : k)
            a /= std::sqrt(ss);
        return k;
    };
    EpisodicSpinorLSHCache cache;
    cache.init(64, 42);
    std::vector<Key> keys, planes, noise;
    for (int i = 0; i < N; i++) {
        auto k = unit();
        cache.append(k.data(), k.data());
        keys.push_back(k);
        noise.push_back(unit());
    }
    for (int i = 0; i < 2 * tables * bits; i++)
        planes.push_back(unit());
    auto address = [&](int t, const Key &x) {
        int b = 0, flip = 0;
        float gap = 2;
        for (int k = 0; k < bits; k++) {
            int j = t * bits + k;
            float v = power(planes[2 * j], x) - power(planes[2 * j + 1], x);
            b |= (v > 0) << k;
            if (std::abs(v) < gap) {
                gap = std::abs(v);
                flip = 1 << k;
            }
        }
        return Address{b, b ^ flip};
    };
    std::vector<int> buckets[tables][1 << bits];
    for (int j = 0; j < N; j++)
        for (int t = 0; t < tables; t++)
            buckets[t][address(t, keys[j]).bucket].push_back(j);
    puts("phase_deg,noise_norm,n,raw_top1,raw_in_candidates,phase_top1,phase_two_probe_top1,raw_"
         "avg_candidates,phase_avg_candidates,phase_two_probe_avg_candidates");
    for (float sigma : {0.f, .1f, .5f})
        for (int angle = 0; angle < 4; angle++) {
            int ok = 0, cand_ok = 0, raw_total = 0, inv_ok[2] = {}, inv_total[2] = {};
            for (int i = 0; i < N; i++) {
                auto q = keys[i];
                float a = angle == 3 ? float(i * 2 * std::numbers::pi / N)
                                     : float(angle * std::numbers::pi / 2);
                float c = std::cos(a), s = std::sin(a), ss = 0;
                for (int j = 0; j < 32; j++) {
                    float x = q[j], y = q[j + 32];
                    q[j] = c * x - s * y + sigma * noise[i][j];
                    q[j + 32] = s * x + c * y + sigma * noise[i][j + 32];
                    ss += q[j] * q[j] + q[j + 32] * q[j + 32];
                }
                for (auto &x : q)
                    x /= std::sqrt(ss);
                int nc = 0;
                ok += cache.retrieve(q.data(), nullptr, &nc) == i;
                raw_total += nc;
                bool in = false;
                Address ids[tables];
                for (int t = 0; t < tables; t++) {
                    in |= cache.hash_table(t, keys[i].data()) == cache.hash_table(t, q.data());
                    ids[t] = address(t, q);
                }
                cand_ok += in;
                float mx = -1;
                int who = -1, visits = 0;
                std::array<bool, N> seen{};
                for (int probe = 0; probe < 2; probe++) {
                    for (int t = 0; t < tables; t++) {
                        for (int j : buckets[t][probe ? ids[t].alt : ids[t].bucket])
                            if (!seen[j]) {
                                seen[j] = true;
                                visits++;
                                float v = power(keys[j], q);
                                if (v > mx) {
                                    mx = v;
                                    who = j;
                                }
                            }
                    }
                    inv_ok[probe] += who == i;
                    inv_total[probe] += visits;
                }
            }
            if (!sigma)
                assert(inv_ok[0] == N);
            printf("%s,%.1f,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f\n",
                   angle == 3   ? "sweep"
                   : angle == 2 ? "180"
                   : angle == 1 ? "90"
                                : "0",
                   sigma, N, ok, cand_ok, inv_ok[0], inv_ok[1], 1. * raw_total / N,
                   1. * inv_total[0] / N, 1. * inv_total[1] / N);
        }
}
