// Zero-dependency C++17 pretraining corpus builder & multi-layer leak firewall (`blood_train_v6.bin`).
// Compiles cleanly on Linux (g++) and macOS (clang++) with zero external libraries (embedded RFC 6234 SHA-256):
//   c++ -O3 -std=c++17 -Wall -Wextra -Werror v8/corpus_v6.cpp -o runs/v8/build/corpus_v6
//
// Upgrades over `v6/corpus.cpp` (which remains frozen for historical `blood_train_v5.bin` reproducibility):
//   1. String/char-escape-aware comment stripping (`code_skeleton`) so inline `//` or `/* */` edits cannot mask leaks.
//   2. Pigeonhole-exact 128-byte code-skeleton run detection (`K=64` seeds + tail seed, stride-1 scan) catching
//      standalone 4-6 line functions embedded inside large files (closing `v6/corpus.cpp`'s <512B + 50%-file hole).
//   3. Shift-invariant (k=24, w=16) rolling-hash winnowing with protected-side containment (`hits / den[prot] >= 0.50`).
//   4. Generics- and visibility-aware Blood declaration lexer (`pub/priv/bare fn name<T>(`, `struct/enum/trait Name`)
//      checked against all 9 evaluation suites exported by `v8/export_eval_guards.py`.
//   5. Enforced auto-generated / transpiled boilerplate policy (`--generated drop|cap|keep`, default `drop`),
//      preventing the 898 MB (`99.91%` generated) SDK binding flood recorded in `runs/v6/corpus.log`.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
using S = std::string_view;
using U = uint64_t;
using std::string;
using std::vector;

namespace {

void require(bool ok, const string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

// -----------------------------------------------------------------------------
// Embedded RFC 6234 SHA-256 (zero OpenSSL / libcrypto dependency)
// -----------------------------------------------------------------------------
struct Sha256 {
    uint32_t h[8];
    uint8_t buf[64];
    uint64_t total = 0;
    size_t buflen = 0;

    Sha256() {
        h[0] = 0x6a09e667u; h[1] = 0xbb67ae85u; h[2] = 0x3c6ef372u; h[3] = 0xa54ff53au;
        h[4] = 0x510e527fu; h[5] = 0x9b05688cu; h[6] = 0x1f83d9abu; h[7] = 0x5be0cd19u;
    }

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

    void update(const uint8_t* data, size_t len) {
        total += len;
        if (buflen > 0) {
            size_t take = std::min(len, 64 - buflen);
            std::memcpy(buf + buflen, data, take);
            buflen += take; data += take; len -= take;
            if (buflen == 64) { compress(buf); buflen = 0; }
        }
        while (len >= 64) {
            compress(data);
            data += 64; len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, data, len);
            buflen = len;
        }
    }

    string hex() {
        uint64_t bits = total * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0;
        while (buflen != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[7 - i] = uint8_t((bits >> (i * 8)) & 0xffu);
        update(len_be, 8);
        static constexpr char lut[] = "0123456789abcdef";
        string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            uint32_t v = h[i];
            for (int j = 0; j < 8; ++j) out[i * 8 + (7 - j)] = lut[(v >> (j * 4)) & 0xfu];
        }
        return out;
    }
};

string digest(S s) {
    Sha256 st;
    st.update(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return st.hex();
}

struct Mapping {
    const char* p = nullptr;
    size_t size = 0;
    explicit Mapping(const fs::path& file) {
        int flags = O_RDONLY;
#ifdef O_NOFOLLOW
        flags |= O_NOFOLLOW;
#endif
        int fd = ::open(file.c_str(), flags);
        require(fd >= 0, "cannot open file: " + file.string());
        struct stat sb {};
        require(::fstat(fd, &sb) == 0 && sb.st_size > 0, "empty or unreadable file: " + file.string());
        size = static_cast<size_t>(sb.st_size);
        p = static_cast<const char*>(::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        ::close(fd);
        require(p != MAP_FAILED, "mmap failed: " + file.string());
    }
    ~Mapping() {
        if (p && p != MAP_FAILED) ::munmap(const_cast<char*>(p), size);
    }
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    template <class Fn>
    void docs(Fn f) const {
        for (size_t i = 0; i < size;) {
            const auto* q = static_cast<const char*>(std::memchr(p + i, 0, size - i));
            size_t j = q ? static_cast<size_t>(q - p) : size;
            if (i < j) f(S{p + i, j - i});
            i = j + 1;
        }
    }
};

inline bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
inline bool is_ident_start(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
inline bool is_ident_char(char c) { return is_ident_start(c) || (c >= '0' && c <= '9'); }

S strip_headers_and_trim(S s) {
    while (true) {
        auto a = s.find_first_not_of(" \t\r\n");
        if (a == S::npos) return {};
        s.remove_prefix(a);
        if (s.substr(0, 9) != "// file: " && s.substr(0, 9) != "// repo: ") break;
        auto l = s.find('\n');
        if (l == S::npos) return {};
        s.remove_prefix(l + 1);
    }
    auto last = s.find_last_not_of(" \t\r\n");
    return last == S::npos ? S{} : s.substr(0, last + 1);
}

string compact_ws(S s) {
    string r;
    r.reserve(s.size());
    for (char c : s) if (!is_ws(c)) r.push_back(c);
    return r;
}

// String- and char-escape-aware comment & whitespace stripper.
string code_skeleton(S s) {
    string out;
    out.reserve(s.size());
    int state = 0; // 0=code, 1=line_cmt, 2=block_cmt, 3=dquote, 4=squote
    for (size_t i = 0; i < s.size();) {
        char c = s[i];
        if (state == 0) {
            if (c == '/' && i + 1 < s.size()) {
                if (s[i + 1] == '/') { state = 1; i += 2; continue; }
                if (s[i + 1] == '*') { state = 2; i += 2; continue; }
            }
            if (c == '"') { state = 3; out.push_back(c); ++i; continue; }
            if (c == '\'') { state = 4; out.push_back(c); ++i; continue; }
            if (!is_ws(c)) out.push_back(c);
            ++i;
        } else if (state == 1) {
            if (c == '\n') state = 0;
            ++i;
        } else if (state == 2) {
            if (c == '*' && i + 1 < s.size() && s[i + 1] == '/') { state = 0; i += 2; }
            else ++i;
        } else if (state == 3) {
            if (c == '\\' && i + 1 < s.size()) {
                if (!is_ws(c)) out.push_back(c);
                if (!is_ws(s[i + 1])) out.push_back(s[i + 1]);
                i += 2; continue;
            }
            if (c == '"') state = 0;
            if (!is_ws(c)) out.push_back(c);
            ++i;
        } else {
            if (c == '\\' && i + 1 < s.size()) {
                if (!is_ws(c)) out.push_back(c);
                if (!is_ws(s[i + 1])) out.push_back(s[i + 1]);
                i += 2; continue;
            }
            if (c == '\'') state = 0;
            if (!is_ws(c)) out.push_back(c);
            ++i;
        }
    }
    return out;
}

bool valid_utf8(S s) {
    for (size_t j = 0; j < s.size();) {
        auto b = static_cast<uint8_t>(s[j++]);
        if (b < 0x80) {
            if ((b < 32 && b != 9 && b != 10 && b != 13) || b == 127) return false;
            continue;
        }
        int n = (b >= 0xc2 && b <= 0xdf) ? 1 : (b >= 0xe0 && b <= 0xef) ? 2 : (b >= 0xf0 && b <= 0xf4) ? 3 : 0;
        if (!n || j + static_cast<size_t>(n) > s.size()) return false;
        auto u = static_cast<uint8_t>(s[j]);
        if ((b == 0xe0 && u < 0xa0) || (b == 0xed && u >= 0xa0) || (b == 0xf0 && u < 0x90) || (b == 0xf4 && u >= 0x90))
            return false;
        while (n--) if ((static_cast<uint8_t>(s[j++]) & 192u) != 128u) return false;
    }
    return true;
}

// Extract top-level/module Blood declaration identifiers (`fn name<T>(`, `struct Name`, `enum Name`, `trait Name`).
vector<string> extract_declared_symbols(S s) {
    vector<string> out;
    size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        // Skip comments and string literals so words inside comments/strings never trigger false symbol hits.
        char c = s[i];
        if (c == '/' && i + 1 < n && s[i + 1] == '/') {
            while (i < n && s[i] != '\n') ++i;
            continue;
        }
        if (c == '/' && i + 1 < n && s[i + 1] == '*') {
            i += 2;
            while (i + 1 < n && !(s[i] == '*' && s[i + 1] == '/')) ++i;
            i += 2;
            continue;
        }
        if (c == '"' || c == '\'') {
            char q = c; ++i;
            while (i < n && s[i] != q) {
                if (s[i] == '\\' && i + 1 < n) i += 2;
                else ++i;
            }
            if (i < n) ++i;
            continue;
        }
        if (is_ident_start(c)) {
            size_t start = i;
            while (i < n && is_ident_char(s[i])) ++i;
            S tok = s.substr(start, i - start);
            if (tok == "fn" || tok == "struct" || tok == "enum" || tok == "trait" || tok == "type") {
                while (i < n && (s[i] == ' ' || s[i] == '\t')) ++i;
                if (i < n && is_ident_start(s[i])) {
                    size_t ns = i;
                    while (i < n && is_ident_char(s[i])) ++i;
                    S name = s.substr(ns, i - ns);
                    if (name.size() >= 4) out.emplace_back(name);
                }
            }
            continue;
        }
        ++i;
    }
    return out;
}

constexpr U POLY_BASE = 0x9E3779B185EBCA87ULL;

inline U splitmix_mix(U x) {
    U z = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline U splitmix_next(U& state) {
    state += 0x9E3779B97F4A7C15ULL;
    return splitmix_mix(state);
}

U poly_pow(int k) {
    U p = 1;
    while (k--) p *= POLY_BASE;
    return p;
}

// Shift-invariant (k, w) rolling-hash winnowing fingerprints over `skel`.
vector<U> winnow_fingerprints(S skel, int k = 24, int w = 16) {
    if (skel.size() < static_cast<size_t>(k)) return {};
    const auto* p = reinterpret_cast<const uint8_t*>(skel.data());
    U pk = poly_pow(k);
    U h = 0;
    for (int i = 0; i < k; ++i) h = h * POLY_BASE + p[i];
    vector<U> hashes;
    hashes.reserve(skel.size() - static_cast<size_t>(k) + 1);
    hashes.push_back(splitmix_mix(h));
    for (size_t i = static_cast<size_t>(k); i < skel.size(); ++i) {
        h = h * POLY_BASE + p[i] - pk * p[i - static_cast<size_t>(k)];
        hashes.push_back(splitmix_mix(h));
    }
    vector<U> out;
    if (hashes.size() <= static_cast<size_t>(w)) {
        out.push_back(*std::min_element(hashes.begin(), hashes.end()));
        return out;
    }
    std::deque<std::pair<size_t, U>> dq;
    size_t last_pos = static_cast<size_t>(-1);
    for (size_t pos = 0; pos < hashes.size(); ++pos) {
        U val = hashes[pos];
        while (!dq.empty() && dq.back().second >= val) dq.pop_back();
        dq.emplace_back(pos, val);
        if (pos + 1 >= static_cast<size_t>(w)) {
            size_t ws = pos + 1 - static_cast<size_t>(w);
            while (!dq.empty() && dq.front().first < ws) dq.pop_front();
            if (dq.front().first != last_pos) {
                last_pos = dq.front().first;
                out.push_back(dq.front().second);
            }
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

// -----------------------------------------------------------------------------
// 4-Layer Evaluation Leak Guard (`GuardV6`)
// -----------------------------------------------------------------------------
struct GuardV6 {
    static constexpr int BUCKETS = 1 << 19;
    int min_run = 128;
    int seed_k = 64;
    double containment_thresh = 0.50;
    int min_winnow_hits = 6;

    struct SeedHit { U h; int doc; int offset; int next; };
    vector<int> bucket = vector<int>(BUCKETS, -1);
    vector<SeedHit> hits;
    vector<string> skels;
    vector<string> labels;

    std::unordered_set<string> exact_sha, compact_sha, code_sha;
    std::unordered_set<string> banned_symbols;
    std::unordered_map<U, vector<int>> winnow_inv;
    vector<int> winnow_den;
    vector<int> counts_scratch;
    U seed_pow = 1;

    explicit GuardV6(int min_code_run = 128) : min_run(min_code_run), seed_k(min_code_run / 2) {
        require(min_code_run >= 32 && (min_code_run % 2) == 0, "min_run must be even >= 32");
        seed_pow = poly_pow(seed_k);
    }

    U rolling_seed_init(const char* data) const {
        U h = 0;
        const auto* p = reinterpret_cast<const uint8_t*>(data);
        for (int i = 0; i < seed_k; ++i) h = h * POLY_BASE + p[i];
        return h;
    }

    void add_symbol(S sym) {
        static const std::unordered_set<string> ignore = {
            "f", "g", "h", "main", "new", "test", "init", "step", "run", "eval",
            "Option", "Result", "Some", "None", "Ok", "Err", "Vec", "Map", "Set", "Bytes"
        };
        string t(sym);
        if (t.size() >= 4 && !ignore.count(t)) banned_symbols.insert(std::move(t));
    }

    size_t load_symbols_file(const fs::path& p) {
        std::ifstream in(p);
        require(in.good(), "cannot open symbols file: " + p.string());
        size_t before = banned_symbols.size();
        string line;
        while (std::getline(in, line)) {
            auto s = strip_headers_and_trim(line);
            if (!s.empty()) add_symbol(s);
        }
        return banned_symbols.size() - before;
    }

    void index(S raw, const string& label) {
        S b = strip_headers_and_trim(raw);
        if (b.empty()) return;
        string comp = compact_ws(b);
        string sk = code_skeleton(b);
        exact_sha.insert(digest(b));
        if (!comp.empty()) compact_sha.insert(digest(comp));
        if (!sk.empty()) code_sha.insert(digest(sk));

        int id = static_cast<int>(skels.size());
        skels.push_back(std::move(sk));
        labels.push_back(label);
        counts_scratch.push_back(0);
        const string& t = skels.back();

        if (t.size() >= static_cast<size_t>(seed_k)) {
            vector<int> offs;
            for (int pos = 0; pos + seed_k <= static_cast<int>(t.size()); pos += seed_k) offs.push_back(pos);
            int tail = static_cast<int>(t.size()) - seed_k;
            if (offs.empty() || offs.back() != tail) offs.push_back(tail);
            for (int pos : offs) {
                U h = rolling_seed_init(t.data() + pos);
                int bidx = static_cast<int>(splitmix_mix(h) & (BUCKETS - 1));
                hits.push_back({h, id, pos, bucket[bidx]});
                bucket[bidx] = static_cast<int>(hits.size()) - 1;
            }
        }

        auto fps = winnow_fingerprints(t);
        winnow_den.push_back(static_cast<int>(fps.size()));
        for (U fp : fps) winnow_inv[fp].push_back(id);
    }

    bool has_code_run(S skel) const {
        if (skel.size() < static_cast<size_t>(seed_k) || hits.empty()) return false;
        const auto* p = reinterpret_cast<const uint8_t*>(skel.data());
        U h = rolling_seed_init(skel.data());
        for (size_t i = 0; i + static_cast<size_t>(seed_k) <= skel.size(); ++i) {
            if (i > 0) {
                h = h * POLY_BASE + p[i + static_cast<size_t>(seed_k) - 1] - seed_pow * p[i - 1];
            }
            int bidx = static_cast<int>(splitmix_mix(h) & (BUCKETS - 1));
            for (int j = bucket[bidx]; j >= 0; j = hits[j].next) {
                const SeedHit& v = hits[j];
                if (v.h != h) continue;
                const string& r = skels[v.doc];
                size_t po = static_cast<size_t>(v.offset);
                if (std::memcmp(skel.data() + i, r.data() + po, static_cast<size_t>(seed_k)) != 0) continue;
                size_t req = r.size() >= static_cast<size_t>(min_run) ? static_cast<size_t>(min_run) : r.size();
                size_t a = 0;
                size_t max_l = std::min({req - static_cast<size_t>(seed_k), i, po});
                while (a < max_l && skel[i - 1 - a] == r[po - 1 - a]) ++a;
                size_t b = static_cast<size_t>(seed_k);
                size_t max_r = std::min({req - a, skel.size() - i, r.size() - po});
                while (b < max_r && skel[i + b] == r[po + b]) ++b;
                if (a + b >= req) return true;
            }
        }
        return false;
    }

    bool has_containment(S skel) {
        if (skel.size() < 24 || winnow_inv.empty()) return false;
        auto fps = winnow_fingerprints(skel);
        vector<int> touched;
        for (U fp : fps) {
            auto it = winnow_inv.find(fp);
            if (it == winnow_inv.end() || it->second.size() > 64) continue;
            for (int id : it->second) {
                if (counts_scratch[id]++ == 0) touched.push_back(id);
            }
        }
        bool leaked = false;
        for (int id : touched) {
            int c = counts_scratch[id];
            counts_scratch[id] = 0;
            int den = winnow_den[id];
            if (!leaked && den >= min_winnow_hits && c >= min_winnow_hits) {
                if (static_cast<double>(c) >= static_cast<double>(den) * containment_thresh) leaked = true;
            }
        }
        return leaked;
    }

    string check(S body, const string& sha_body, const string& sha_comp, const string& skel, const string& sha_code) {
        if (!banned_symbols.empty()) {
            for (const string& sym : extract_declared_symbols(body)) {
                if (banned_symbols.count(sym)) return "eval_symbol";
            }
        }
        if (exact_sha.count(sha_body)) return "eval_sha";
        if (!sha_comp.empty() && compact_sha.count(sha_comp)) return "eval_compact_sha";
        if (!sha_code.empty() && code_sha.count(sha_code)) return "eval_code_sha";
        if (has_code_run(skel)) return "eval_code_run128";
        if (has_containment(skel)) return "eval_containment";
        return "";
    }
};

// -----------------------------------------------------------------------------
// Auto-Generated / Transpiled / Numeric-Dump Boilerplate Detector
// -----------------------------------------------------------------------------
bool is_generated_or_transpiled(S body, S rel_path = {}) {
    S head = body.substr(0, std::min<size_t>(body.size(), 1536));
    string low;
    low.reserve(head.size());
    for (char c : head) low.push_back((c >= 'A' && c <= 'Z') ? char(c + 32) : c);
    static const char* markers[] = {
        "do not edit", "code generated", "auto-generated", "autogenerated",
        "@generated", "generated by ", "generated from ", "transpiled from ",
        "automatically generated"
    };
    for (const char* m : markers) {
        if (low.find(m) != string::npos) return true;
    }
    if (!rel_path.empty()) {
        string rlow;
        rlow.reserve(rel_path.size());
        for (char c : rel_path) rlow.push_back((c >= 'A' && c <= 'Z') ? char(c + 32) : c);
        if (rlow.find("/generated/") != string::npos || rlow.find(".gen.blood") != string::npos) return true;
    }
    // Giant numeric lookup-table detector (>16 KB where >65% of non-space chars are digits/commas/hex).
    if (body.size() >= 16384) {
        size_t non_ws = 0, num_punct = 0;
        for (char c : body) {
            if (is_ws(c)) continue;
            ++non_ws;
            if ((c >= '0' && c <= '9') || c == ',' || c == 'x' || (c >= 'a' && c <= 'f') || c == '_') ++num_punct;
        }
        if (non_ws > 0 && num_punct * 100 >= non_ws * 72) return true;
    }
    return false;
}

bool has_blood_structure(S body) {
    if (body.size() < 64) return false;
    if (body.substr(0, 10) == "namespace " || body.find("\nnamespace ") != S::npos) return true;
    if (body.substr(0, 7) == "pub fn " || body.find("\npub fn ") != S::npos) return true;
    if (body.substr(0, 3) == "fn " || body.find("\nfn ") != S::npos) return true;
    if (body.substr(0, 11) == "pub struct " || body.find("\npub struct ") != S::npos) return true;
    if (body.substr(0, 9) == "pub enum " || body.find("\npub enum ") != S::npos) return true;
    return false;
}

// Open-addressed hash set for 64-byte code-skeleton winnowed anchors (90% train near-dedup).
struct TrainAnchorSet {
    vector<U> keys;
    size_t used = 0;
    explicit TrainAnchorSet(size_t pow2 = 1u << 25) : keys(pow2, 0) {}

    U& slot(U k) {
        U key = (k == 0) ? 1ULL : k;
        size_t mask = keys.size() - 1;
        size_t i = static_cast<size_t>(splitmix_mix(key) & mask);
        while (keys[i] != 0 && keys[i] != key) i = (i + 1) & mask;
        return keys[i];
    }

    bool contains(U k) {
        U key = (k == 0) ? 1ULL : k;
        return slot(key) == key;
    }

    void add(const vector<U>& fps) {
        for (U f : fps) {
            U key = (f == 0) ? 1ULL : f;
            U& v = slot(key);
            if (!v) { v = key; ++used; }
        }
        require(used < static_cast<size_t>(static_cast<double>(keys.size()) * 0.80), "TrainAnchorSet capacity exceeded");
    }
};

enum class GenPolicy { Drop, Keep, Cap };

struct Stats {
    size_t docs = 0, bytes = 0;
    void add(size_t n) { ++docs; bytes += n; }
};

struct PackedDoc {
    string payload;
    string sha_body;
    string group;
    bool is_gen = false;
};

// -----------------------------------------------------------------------------
// Deterministic Self-Test Suite
// -----------------------------------------------------------------------------
void selftest() {
    // 1. RFC 6234 NIST SHA-256 test vectors (0-byte, 3-byte, and multi-block 56-byte).
    require(digest("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "sha256 empty");
    require(digest("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "sha256 abc");
    require(digest("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "sha256 448b");

    // 2. Header stripping in either order + comment stripping preserving string literals.
    require(strip_headers_and_trim(" \n// file: A\n// repo: B\n  hi \r\n") == "hi", "header order 1");
    require(strip_headers_and_trim("// repo: B\n// file: A\nhi\n") == "hi", "header order 2");
    string sk = code_skeleton("pub fn f() -> str { /* blk */ \"http://x//y/*z*/\" // tail\n}");
    require(sk.find("http://x//y/*z*/") != string::npos && sk.find("blk") == string::npos && sk.find("tail") == string::npos,
            "code_skeleton literal vs comment");

    // 3. UTF-8 validator.
    require(valid_utf8("namespace ok\n// π\n") && !valid_utf8(S{"a\0b", 3}) && !valid_utf8("\xf0\x80\x80\x80"), "utf8");

    // 4. Pigeonhole 128-byte code-skeleton run across ALL 128 phase offsets + injected comments,
    //    AND embedded inside a 16 KB unrelated candidate file!
    U rng = 42;
    string big_prot;
    for (int i = 0; i < 180; ++i) {
        big_prot += "pub fn pfn_" + std::to_string(i) + "(x: u64) -> u64 { return x * " +
                    std::to_string(splitmix_next(rng) % 997 + 3) + " + " + std::to_string(i * 17 + 5) + " }\n";
    }
    GuardV6 g(128);
    g.index(big_prot, "prot_big");
    g.add_symbol("secret_generic_fn");

    string prefix_noise, suffix_noise;
    for (int i = 0; i < 160; ++i) {
        prefix_noise += "pub fn clean_a_" + std::to_string(i) + "(z: u64) -> u64 { (z ^ " + std::to_string(i * 31 + 7) + ") }\n";
        suffix_noise += "pub fn clean_b_" + std::to_string(i) + "(z: u64) -> u64 { (z + " + std::to_string(i * 43 + 9) + ") }\n";
    }
    string prot_skel = code_skeleton(big_prot);
    for (size_t off = 0; off < 128; ++off) {
        string slice128 = prot_skel.substr(off + 17, 128);
        // Inject whitespace & inline comments inside the 128-byte skeleton slice!
        string disguised = slice128.substr(0, 45) + " /* injected */ // line\n   " +
                           slice128.substr(45, 45) + "\n// cmt2\n" + slice128.substr(90);
        string cand = prefix_noise + disguised + suffix_noise;
        require(cand.size() > 14000, "cand size");
        require(g.has_code_run(code_skeleton(cand)), "missed 128B run at phase " + std::to_string(off));

        string slice127 = prot_skel.substr(off + 17, 127);
        require(!g.has_code_run(slice127), "false 127B hit");
    }

    // 5. Generics & private-fn symbol guard + generated-code detector.
    string gen_cand = "namespace s\npub fn secret_generic_fn<T>(xs: [T]) -> u64 { 0 }\n";
    string sk_gen = code_skeleton(gen_cand);
    require(g.check(gen_cand, digest(gen_cand), digest(compact_ws(gen_cand)), sk_gen, digest(sk_gen)) == "eval_symbol",
            "generics symbol guard");
    require(is_generated_or_transpiled("// Code generated by alchemy-distilled. DO NOT EDIT.\nnamespace aws\n"),
            "generated marker");
    require(!is_generated_or_transpiled("namespace hand_written\npub fn generator_step(x: u64) -> u64 { x + 1 }\n"),
            "handwritten identifier 'generator_step' must not false-trigger");

    // 6. Clean candidate passes with zero false positives.
    string clean_cand = "namespace clean\n" + prefix_noise;
    string clean_sk = code_skeleton(clean_cand);
    require(g.check(clean_cand, digest(clean_cand), digest(compact_ws(clean_cand)), clean_sk, digest(clean_sk)).empty(),
            "clean candidate false positive");

    std::cout << "[corpus_v6] selftest ok\n";
}

// -----------------------------------------------------------------------------
// Audit Mode (`corpus_v6 audit ...`)
// -----------------------------------------------------------------------------
int run_audit(int argc, char** argv) {
    vector<fs::path> guards;
    fs::path symbols_file;
    vector<fs::path> targets;
    int min_run = 128;

    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        if (a == "--guard" && i + 1 < argc) guards.emplace_back(argv[++i]);
        else if (a == "--symbols" && i + 1 < argc) symbols_file = argv[++i];
        else if (a == "--target" && i + 1 < argc) targets.emplace_back(argv[++i]);
        else if (a == "--min-run" && i + 1 < argc) min_run = std::stoi(argv[++i]);
        else throw std::runtime_error("unknown audit arg: " + a);
    }
    require(!guards.empty() && !targets.empty(),
            "usage: corpus_v6 audit --guard VAL.bin [--guard TEST.bin ...] [--symbols SYMS.txt] --target CORPUS.bin");

    GuardV6 guard(min_run);
    for (const auto& gp : guards) {
        Mapping m(gp);
        size_t before = guard.skels.size();
        size_t idx = 0;
        m.docs([&](S raw) { guard.index(raw, gp.filename().string() + "#" + std::to_string(idx++)); });
        std::cout << "[audit] indexed " << gp.string() << ": " << (guard.skels.size() - before)
                  << " docs (" << m.size << " B)\n";
    }
    if (!symbols_file.empty()) {
        size_t n = guard.load_symbols_file(symbols_file);
        std::cout << "[audit] loaded " << n << " protected symbols from " << symbols_file.string() << "\n";
    }

    size_t total_leaks = 0;
    for (const auto& tp : targets) {
        Mapping m(tp);
        std::map<string, Stats> counts;
        size_t docs = 0, gen_docs = 0, gen_bytes = 0, leaks = 0;
        m.docs([&](S raw) {
            ++docs;
            S b = strip_headers_and_trim(raw);
            if (is_generated_or_transpiled(b)) { ++gen_docs; gen_bytes += raw.size(); }
            string comp = compact_ws(b);
            string sk = code_skeleton(b);
            string r = b.empty() ? "empty" : guard.check(b, digest(b), digest(comp), sk, digest(sk));
            if (r.empty()) counts["clean"].add(raw.size());
            else { counts[r].add(raw.size()); ++leaks; }
        });
        total_leaks += leaks;
        std::cout << "[audit] target " << tp.string() << ": docs=" << docs << " bytes=" << m.size
                  << " leaks=" << leaks << " generated=" << gen_docs << " (" << gen_bytes << " B)\n";
        for (const auto& [k, st] : counts) {
            std::cout << "  " << std::left << std::setw(20) << k << " docs=" << std::setw(8) << st.docs
                      << " bytes=" << st.bytes << "\n";
        }
    }
    return total_leaks == 0 ? 0 : 2;
}

// -----------------------------------------------------------------------------
// Build Mode (`corpus_v6 build ...`)
// -----------------------------------------------------------------------------
struct SrcDirSpec {
    string label;
    fs::path dir;
    int reps = 1;
};

int run_build(int argc, char** argv) {
    fs::path out_dir, dest_bin, symbols_file, base_bin;
    vector<fs::path> guards;
    vector<SrcDirSpec> src_dirs;
    std::map<string, int> rep_overrides;
    int min_run = 128;
    GenPolicy gen_policy = GenPolicy::Drop;
    double gen_cap_pct = 2.0;
    U seed = 8206ULL;
    size_t anchor_pow2 = 1u << 25;

    for (int i = 2; i < argc; ++i) {
        string a = argv[i];
        if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
        else if (a == "--dest" && i + 1 < argc) dest_bin = argv[++i];
        else if (a == "--guard" && i + 1 < argc) guards.emplace_back(argv[++i]);
        else if (a == "--symbols" && i + 1 < argc) symbols_file = argv[++i];
        else if (a == "--base-bin" && i + 1 < argc) base_bin = argv[++i];
        else if (a == "--src-dir" && i + 1 < argc) {
            string spec = argv[++i];
            auto eq = spec.find('=');
            require(eq != string::npos && eq > 0, "--src-dir expects LABEL=PATH");
            src_dirs.push_back({spec.substr(0, eq), fs::path(spec.substr(eq + 1)), 1});
        } else if (a == "--repeat" && i + 1 < argc) {
            string spec = argv[++i];
            auto eq = spec.find('=');
            require(eq != string::npos && eq > 0, "--repeat expects LABEL=INT");
            int r = std::stoi(spec.substr(eq + 1));
            require(r >= 1 && r <= 200, "repeat out of range [1, 200]");
            rep_overrides[spec.substr(0, eq)] = r;
        } else if (a == "--min-run" && i + 1 < argc) min_run = std::stoi(argv[++i]);
        else if (a == "--generated" && i + 1 < argc) {
            string m = argv[++i];
            if (m == "drop") gen_policy = GenPolicy::Drop;
            else if (m == "keep") gen_policy = GenPolicy::Keep;
            else if (m == "cap") gen_policy = GenPolicy::Cap;
            else throw std::runtime_error("--generated must be drop|cap|keep");
        } else if (a == "--generated-cap-pct" && i + 1 < argc) gen_cap_pct = std::stod(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (a == "--small-table") anchor_pow2 = 1u << 18;
        else throw std::runtime_error("unknown build arg: " + a);
    }

    require(!out_dir.empty() && !dest_bin.empty(), "build requires --out-dir and --dest");
    require(!guards.empty(), "build requires at least one --guard file");
    require(!base_bin.empty() || !src_dirs.empty(), "build requires --base-bin and/or --src-dir");
    require(!fs::exists(dest_bin) && !fs::exists(dest_bin.string() + ".partial"),
            "destination exists, refusing to overwrite: " + dest_bin.string());
    require(fs::create_directories(out_dir), "new --out-dir required: " + out_dir.string());

    for (auto& sd : src_dirs) {
        auto it = rep_overrides.find(sd.label);
        if (it != rep_overrides.end()) sd.reps = it->second;
    }

    GuardV6 guard(min_run);
    for (const auto& gp : guards) {
        Mapping m(gp);
        size_t before = guard.skels.size();
        size_t idx = 0;
        m.docs([&](S raw) { guard.index(raw, gp.filename().string() + "#" + std::to_string(idx++)); });
        std::cout << "[corpus_v6] guard " << gp.string() << ": " << (guard.skels.size() - before)
                  << " docs (" << m.size << " B) sha256=" << digest({m.p, m.size}) << "\n";
    }
    if (!symbols_file.empty()) {
        size_t n = guard.load_symbols_file(symbols_file);
        std::cout << "[corpus_v6] protected symbols: " << n << " (" << symbols_file.string() << ")\n";
    }

    TrainAnchorSet train_anchors(anchor_pow2);
    std::unordered_set<string> seen_code_sha;
    vector<PackedDoc> unique_kept;
    vector<PackedDoc> capped_gen_pool;
    std::map<string, Stats> stats;

    std::ofstream audit(out_dir / "audit.tsv");
    audit.exceptions(std::ios::badbit | std::ios::failbit);
    audit << "group\trel_path\tsha256_body\tsha256_code\tbytes\twinnow64\thits64\tgenerated\tdecision\n";

    auto consider = [&](S raw_payload, const string& group, S rel_path, int reps) {
        S b = strip_headers_and_trim(raw_payload);
        size_t n = raw_payload.size();
        string reason;
        bool is_gen = !b.empty() && is_generated_or_transpiled(b, rel_path);

        if (!valid_utf8(raw_payload) || (!rel_path.empty() && (!valid_utf8(rel_path) || rel_path.find_first_of("\r\n") != S::npos))) {
            reason = "invalid_utf8";
        } else if (b.empty()) {
            reason = "empty";
        } else if (!has_blood_structure(b)) {
            reason = "no_blood_structure";
        }

        string sha_body = b.empty() ? string(64, '0') : digest(b);
        string comp = reason.empty() ? compact_ws(b) : string{};
        string sha_comp = comp.empty() ? string{} : digest(comp);
        string sk = reason.empty() ? code_skeleton(b) : string{};
        string sha_code = sk.empty() ? string(64, '0') : digest(sk);

        if (reason.empty()) {
            reason = guard.check(b, sha_body, sha_comp, sk, sha_code);
        }
        if (reason.empty() && is_gen && gen_policy == GenPolicy::Drop) {
            reason = "generated_drop";
        }
        if (reason.empty() && seen_code_sha.count(sha_code)) {
            reason = "exact_code_dup";
        }

        vector<U> fps;
        size_t hits = 0;
        if (reason.empty()) {
            fps = winnow_fingerprints(sk, 64, 8);
            for (U fp : fps) if (train_anchors.contains(fp)) ++hits;
            if (fps.size() >= 8 && hits * 10 >= fps.size() * 9) {
                reason = "train_covered90";
            }
        }

        if (reason.empty()) {
            seen_code_sha.insert(sha_code);
            train_anchors.add(fps);
            string formatted;
            if (!rel_path.empty()) {
                formatted = "// repo: " + group + "\n// file: " + string(rel_path) + "\n";
                formatted.append(b.data(), b.size());
                formatted.push_back('\n');
            } else {
                formatted.assign(raw_payload.data(), raw_payload.size());
                if (formatted.empty() || formatted.back() != '\n') formatted.push_back('\n');
            }

            if (is_gen && gen_policy == GenPolicy::Cap) {
                reason = "generated_staged";
                capped_gen_pool.push_back({std::move(formatted), sha_body, group, true});
            } else {
                reason = "keep";
                for (int r = 0; r < reps; ++r) {
                    unique_kept.push_back({formatted, sha_body, group, is_gen});
                }
            }
        }

        stats[group + "." + reason].add(n);
        audit << group << "\t" << (rel_path.empty() ? "-" : string(rel_path)) << "\t" << sha_body << "\t"
              << sha_code << "\t" << n << "\t" << fps.size() << "\t" << hits << "\t" << (is_gen ? 1 : 0)
              << "\t" << reason << "\n";
    };

    if (!base_bin.empty()) {
        Mapping bm(base_bin);
        int base_reps = rep_overrides.count("base") ? rep_overrides["base"] : 1;
        bm.docs([&](S raw) { consider(raw, "base", {}, base_reps); });
    }

    for (const auto& sd : src_dirs) {
        require(fs::exists(sd.dir) && !fs::is_symlink(sd.dir), "missing or symlink src-dir: " + sd.dir.string());
        vector<fs::path> files;
        for (auto it = fs::recursive_directory_iterator(sd.dir); it != fs::recursive_directory_iterator(); ++it) {
            if (it->is_symlink()) {
                it.disable_recursion_pending();
                continue;
            }
            if (it->is_directory()) {
                string dn = it->path().filename().string();
                if (dn == ".git" || dn == ".blood" || dn == "node_modules" || dn == "target") {
                    it.disable_recursion_pending();
                    continue;
                }
            }
            if (it->is_regular_file() && it->path().extension() == ".blood") {
                files.push_back(it->path());
            }
        }
        std::sort(files.begin(), files.end());
        for (const auto& fp : files) {
            struct stat sb {};
            if (::stat(fp.c_str(), &sb) != 0 || sb.st_size <= 0) continue;
            Mapping fm(fp);
            string rel = fp.lexically_relative(sd.dir).generic_string();
            consider({fm.p, fm.size}, sd.label, rel, sd.reps);
        }
    }

    // Apply optional `--generated cap` budget strictly relative to non-generated bytes.
    size_t non_gen_bytes = 0;
    for (const auto& d : unique_kept) if (!d.is_gen) non_gen_bytes += d.payload.size() + 1;
    if (gen_policy == GenPolicy::Cap && !capped_gen_pool.empty() && non_gen_bytes > 0) {
        U cap_rng = seed ^ 0xC0FFEEULL;
        for (size_t i = capped_gen_pool.size(); i > 1; --i) {
            std::swap(capped_gen_pool[i - 1], capped_gen_pool[splitmix_next(cap_rng) % i]);
        }
        size_t max_gen_bytes = static_cast<size_t>(static_cast<double>(non_gen_bytes) * (gen_cap_pct / 100.0));
        size_t added_gen = 0;
        for (auto& gd : capped_gen_pool) {
            if (added_gen + gd.payload.size() + 1 > max_gen_bytes) {
                stats[gd.group + ".generated_cap_drop"].add(gd.payload.size());
                continue;
            }
            added_gen += gd.payload.size() + 1;
            stats[gd.group + ".generated_cap_keep"].add(gd.payload.size());
            unique_kept.push_back(std::move(gd));
        }
    }
    audit.close();
    require(!unique_kept.empty(), "no clean documents survived filtering");

    // Deterministic Fisher-Yates shuffle via SplitMix64.
    U shuf_rng = seed;
    for (size_t i = unique_kept.size(); i > 1; --i) {
        std::swap(unique_kept[i - 1], unique_kept[splitmix_next(shuf_rng) % i]);
    }

    if (dest_bin.has_parent_path()) fs::create_directories(dest_bin.parent_path());
    fs::path tmp = dest_bin.string() + ".partial";
    std::ofstream bin_out(tmp, std::ios::binary);
    std::ofstream manifest(out_dir / "manifest.tsv");
    bin_out.exceptions(std::ios::badbit | std::ios::failbit);
    manifest.exceptions(std::ios::badbit | std::ios::failbit);
    manifest << "start\tlength\tgroup\tsha256_body\n";

    size_t offset = 0;
    for (const auto& d : unique_kept) {
        bin_out.write(d.payload.data(), static_cast<std::streamsize>(d.payload.size()));
        bin_out.put('\0');
        manifest << offset << "\t" << d.payload.size() << "\t" << d.group << "\t" << d.sha_body << "\n";
        offset += d.payload.size() + 1;
    }
    bin_out.close();
    manifest.close();

    // Post-write readback verification via mmap before atomic rename.
    Mapping check(tmp);
    size_t idx = 0;
    check.docs([&](S raw) {
        require(idx < unique_kept.size() && raw == S(unique_kept[idx].payload) &&
                digest(strip_headers_and_trim(raw)) == unique_kept[idx].sha_body,
                "post-write verification mismatch at doc " + std::to_string(idx));
        ++idx;
    });
    require(check.size == offset && idx == unique_kept.size(), "packed byte length mismatch");
    string final_sha = digest({check.p, check.size});
    fs::rename(tmp, dest_bin);

    for (const auto& [k, st] : stats) {
        std::cout << k << " " << st.docs << " " << st.bytes << "\n";
    }
    std::cout << "packed " << idx << " " << offset << "\nsha256 " << final_sha << "\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1 || (argc == 2 && string(argv[1]) == "--selftest")) {
            selftest();
            return 0;
        }
        string cmd = argv[1];
        if (cmd == "audit") return run_audit(argc, argv);
        if (cmd == "build") return run_build(argc, argv);
        throw std::runtime_error("usage: corpus_v6 [--selftest | audit ... | build ...]");
    } catch (const std::exception& e) {
        std::cerr << "[corpus_v6] ERROR: " << e.what() << "\n";
        return 1;
    }
}
