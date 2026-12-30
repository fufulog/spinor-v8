// Batched Othello library called from Python through ctypes.
//   rules      : children / apply / result for arrays of positions
//   zero-param : the recursion X(s) = sum_a 1/X(s.a), plus plain negamax controls
//   mcts       : a line-by-line port of alpha-zero-general's MCTS, run in lockstep over many games
#include "board.h"
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>
#include <omp.h>

static const double INF = std::numeric_limits<double>::infinity();

static inline double sign_score(int diff) { return diff > 0 ? 1.0 : diff < 0 ? -1.0 : 0.0; }

// ---------------------------------------------------------------- zero-parameter recursion
// X is the conductance of a position for the side to move. A branch is as easy to take as the
// reply behind it is hard: X(s) = sum over moves of 1 / X(position after the move).
// Boundary: X = 1 at the horizon, infinity / 0 / 1 at a won / lost / drawn end of game.
static u64 g_nodes;
#pragma omp threadprivate(g_nodes)

static double conductance(u64 P, u64 O, int depth) {
    g_nodes++;
    if (depth == 0) return 1.0;
    u64 m = mobility(P, O);
    if (!m) {
        if (!mobility(O, P)) {
            const int diff = pc(P) - pc(O);
            return diff > 0 ? INF : diff < 0 ? 0.0 : 1.0;
        }
        return 1.0 / conductance(O, P, depth);
    }
    if (depth == 1) return pc(m);
    double sum = 0;
    while (m) {
        const int sq = __builtin_ctzll(m);
        m &= m - 1;
        u64 nP, nO;
        play(P, O, sq, nP, nO);
        const double child = conductance(nP, nO, depth - 1);
        if (child == 0.0) return INF;
        sum += 1.0 / child;
    }
    return sum;
}

// ---------------------------------------------------------------- hard negamax controls
enum Leaf { LEAF_ZERO = 0, LEAF_MOBILITY = 1, LEAF_DISCS = 2, LEAF_SQUARES = 3 };

// Classic hand-made square weights (Yoshioka et al. 1999), the usual fixed Othello heuristic.
static const double SQUARES[64] = {
    1.00, -0.25, 0.10, 0.05, 0.05, 0.10, -0.25, 1.00, -0.25, -0.25, 0.01, 0.01, 0.01, 0.01, -0.25, -0.25,
    0.10, 0.01,  0.05, 0.02, 0.02, 0.05, 0.01,  0.10, 0.05,  0.01,  0.02, 0.01, 0.01, 0.02, 0.01,  0.05,
    0.05, 0.01,  0.02, 0.01, 0.01, 0.02, 0.01,  0.05, 0.10,  0.01,  0.05, 0.02, 0.02, 0.05, 0.01,  0.10,
    -0.25, -0.25, 0.01, 0.01, 0.01, 0.01, -0.25, -0.25, 1.00, -0.25, 0.10, 0.05, 0.05, 0.10, -0.25, 1.00};

static double leaf_value(u64 P, u64 O, int leaf) {
    if (leaf == LEAF_ZERO) return 0.0;
    if (leaf == LEAF_MOBILITY) {
        const double a = pc(mobility(P, O)), b = pc(mobility(O, P));
        return (a - b) / (a + b + 1.0);
    }
    if (leaf == LEAF_DISCS) return (pc(P) - pc(O)) / 65.0;
    double v = 0;
    for (u64 b = P; b; b &= b - 1) v += SQUARES[__builtin_ctzll(b)];
    for (u64 b = O; b; b &= b - 1) v -= SQUARES[__builtin_ctzll(b)];
    return v / 16.0;
}

static double negamax(u64 P, u64 O, int depth, double alpha, double beta, int leaf) {
    g_nodes++;
    u64 m = mobility(P, O);
    if (!m) {
        if (!mobility(O, P)) return 10.0 * sign_score(pc(P) - pc(O));
        return depth == 0 ? leaf_value(P, O, leaf) : -negamax(O, P, depth, -beta, -alpha, leaf);
    }
    if (depth == 0) return leaf_value(P, O, leaf);
    double best = -INF;
    while (m) {
        const int sq = __builtin_ctzll(m);
        m &= m - 1;
        u64 nP, nO;
        play(P, O, sq, nP, nO);
        const double v = -negamax(nP, nO, depth - 1, -beta, -alpha, leaf);
        if (v > best) best = v;
        if (best > alpha) alpha = best;
        if (alpha >= beta) break;
    }
    return best;
}

static inline u64 splitmix(u64 &s) {
    u64 z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

extern "C" {

void oth_mobility(int n, const u64 *P, const u64 *O, u64 *out) {
#pragma omp parallel for schedule(static) if (n > 2048)
    for (int i = 0; i < n; i++) out[i] = mobility(P[i], O[i]);
}

// A pass is move 64. Positions with no move for either side are left unchanged.
void oth_apply(int n, const u64 *P, const u64 *O, const int8_t *mv, u64 *nP, u64 *nO) {
    for (int i = 0; i < n; i++) play(P[i], O[i], mv[i], nP[i], nO[i]);
}

// Children of every position, seen from the side to move after the move. off has n+1 entries.
// A forced pass gives one child with move 64; a finished game gives none. Returns the total.
int oth_children(int n, const u64 *P, const u64 *O, int32_t *off, u64 *cP, u64 *cO, int8_t *mv, int cap) {
    std::vector<u64> mob(n);
    int k = 0;
    for (int i = 0; i < n; i++) {
        off[i] = k;
        mob[i] = mobility(P[i], O[i]);
        k += mob[i] ? pc(mob[i]) : mobility(O[i], P[i]) != 0;
    }
    off[n] = k;
    if (k > cap) return -1;
#pragma omp parallel for schedule(static) if (n > 512) num_threads(4)
    for (int i = 0; i < n; i++) {
        int j = off[i];
        u64 m = mob[i];
        if (!m) { if (off[i + 1] > j) { cP[j] = O[i]; cO[j] = P[i]; mv[j] = PASS; } continue; }
        for (; m; m &= m - 1, j++) {
            const int sq = __builtin_ctzll(m);
            play(P[i], O[i], sq, cP[j], cO[j]);
            mv[j] = (int8_t)sq;
        }
    }
    return k;
}

// Root move choice for the zero-parameter recursion. Among equal moves one is drawn at random.
u64 oth_conductance_moves(int n, const u64 *P, const u64 *O, int depth, u64 seed, int8_t *best, double *score) {
    u64 total = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : total)
    for (int i = 0; i < n; i++) {
        g_nodes = 0;
        u64 m = mobility(P[i], O[i]), rng = seed ^ (P[i] * 0x9E3779B97F4A7C15ull) ^ O[i];
        best[i] = PASS;
        score[i] = -1;
        int ties = 0;
        for (; m; m &= m - 1) {
            const int sq = __builtin_ctzll(m);
            u64 nP, nO;
            play(P[i], O[i], sq, nP, nO);
            const double s = 1.0 / conductance(nP, nO, depth - 1);
            if (s > score[i]) { score[i] = s; best[i] = (int8_t)sq; ties = 1; }
            else if (s == score[i] && splitmix(rng) % ++ties == 0) best[i] = (int8_t)sq;
        }
        total += g_nodes;
    }
    return total;
}

void oth_conductance(int n, const u64 *P, const u64 *O, int depth, double *X) {
#pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < n; i++) X[i] = conductance(P[i], O[i], depth);
}

u64 oth_negamax_moves(int n, const u64 *P, const u64 *O, int depth, int leaf, u64 seed, int8_t *best, double *score) {
    u64 total = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : total)
    for (int i = 0; i < n; i++) {
        g_nodes = 0;
        u64 m = mobility(P[i], O[i]), rng = seed ^ (P[i] * 0x9E3779B97F4A7C15ull) ^ O[i];
        best[i] = PASS;
        score[i] = -INF;
        int ties = 0;
        for (; m; m &= m - 1) {
            const int sq = __builtin_ctzll(m);
            u64 nP, nO;
            play(P[i], O[i], sq, nP, nO);
            const double s = -negamax(nP, nO, depth - 1, -INF, INF, leaf);
            if (s > score[i]) { score[i] = s; best[i] = (int8_t)sq; ties = 1; }
            else if (s == score[i] && splitmix(rng) % ++ties == 0) best[i] = (int8_t)sq;
        }
        total += g_nodes;
    }
    return total;
}

// n positions reached by `plies` uniformly random legal moves; games that end early are redrawn.
void oth_random_positions(int n, int plies, u64 seed, u64 *P, u64 *O) {
    for (int i = 0; i < n; i++) {
        u64 rng = seed * 1000003ull + i;
        for (;;) {
            u64 p = START_P, o = START_O;
            int k = 0;
            for (; k < plies; k++) {
                u64 m = mobility(p, o);
                if (!m) break;
                int r = splitmix(rng) % pc(m);
                while (r--) m &= m - 1;
                u64 np, no;
                play(p, o, __builtin_ctzll(m), np, no);
                p = np; o = no;
            }
            if (k == plies && mobility(p, o)) { P[i] = p; O[i] = o; break; }
        }
    }
}

u64 oth_perft(u64 P, u64 O, int depth) {
    if (depth == 0) return 1;
    u64 m = mobility(P, O);
    if (!m) return mobility(O, P) ? oth_perft(O, P, depth - 1) : 1;
    u64 total = 0;
    for (; m; m &= m - 1) {
        u64 nP, nO;
        play(P, O, __builtin_ctzll(m), nP, nO);
        total += oth_perft(nP, nO, depth - 1);
    }
    return total;
}
}

// ---------------------------------------------------------------- alpha-zero-general MCTS
struct Key {
    u64 P, O;
    bool operator==(const Key &k) const { return P == k.P && O == k.O; }
};
struct KeyHash {
    size_t operator()(const Key &k) const { return (k.P * 0x9E3779B97F4A7C15ull) ^ ((k.O << 23 | k.O >> 41) * 0xBF58476D1CE4E5B9ull); }
};
struct Edge { int8_t mv; int n; float prior; double q; };
struct Node { int visits = 0; std::vector<Edge> edges; };

struct Tree {
    std::unordered_map<Key, Node, KeyHash> nodes;
    std::vector<std::pair<Node *, int>> path;
    Key leaf;
};

struct Forest { std::vector<Tree> trees; double cpuct; };

static void backup(Tree &t, double v) {  // v is the value for the player who moved into the leaf
    for (int i = (int)t.path.size() - 1; i >= 0; i--) {
        Node *nd = t.path[i].first;
        Edge &e = nd->edges[t.path[i].second];
        e.q = (e.n * e.q + v) / (e.n + 1);
        e.n++;
        nd->visits++;
        v = -v;
    }
}

extern "C" {
void *mcts_new(int games, double cpuct) {
    Forest *f = new Forest;
    f->trees.resize(games);
    f->cpuct = cpuct;
    return f;
}
void mcts_free(void *h) { delete (Forest *)h; }

// One simulation per listed game. Writes the leaf that needs a network call; need[i] = 0 when the
// simulation ended on a finished game and was already backed up.
void mcts_select(void *h, int n, const int32_t *game, const u64 *P, const u64 *O, u64 *lP, u64 *lO, uint8_t *need) {
    Forest *f = (Forest *)h;
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) {
        Tree &t = f->trees[game[i]];
        t.path.clear();
        u64 p = P[i], o = O[i];
        for (;;) {
            if (!mobility(p, o) && !mobility(o, p)) {
                // Same convention as the reference code: anything but a win counts as a loss.
                backup(t, pc(p) > pc(o) ? -1.0 : 1.0);
                need[i] = 0;
                break;
            }
            auto it = t.nodes.find({p, o});
            if (it == t.nodes.end()) {
                t.leaf = {p, o};
                lP[i] = p; lO[i] = o; need[i] = 1;
                break;
            }
            Node &nd = it->second;
            double best = -INF;
            int bi = -1;
            for (int k = 0; k < (int)nd.edges.size(); k++) {
                const Edge &e = nd.edges[k];
                const double u = e.n ? e.q + f->cpuct * e.prior * std::sqrt((double)nd.visits) / (1 + e.n)
                                     : f->cpuct * e.prior * std::sqrt(nd.visits + 1e-8);
                if (u > best) { best = u; bi = k; }
            }
            t.path.push_back({&nd, bi});
            u64 np, no;
            play(p, o, nd.edges[bi].mv, np, no);
            p = np; o = no;
        }
    }
}

// policy: n x 65 probabilities, value: n values for the side to move at the leaf.
void mcts_expand(void *h, int n, const int32_t *game, const float *policy, const float *value) {
    Forest *f = (Forest *)h;
#pragma omp parallel for schedule(dynamic, 8)
    for (int i = 0; i < n; i++) {
        Tree &t = f->trees[game[i]];
        Node nd;
        u64 m = mobility(t.leaf.P, t.leaf.O);
        const float *pi = policy + 65 * (size_t)i;
        if (!m) nd.edges.push_back({PASS, 0, 1.0f, 0.0});
        double sum = 0;
        for (; m; m &= m - 1) {
            const int sq = __builtin_ctzll(m);
            nd.edges.push_back({(int8_t)sq, 0, pi[sq], 0.0});
            sum += pi[sq];
        }
        if (nd.edges[0].mv != PASS)
            for (Edge &e : nd.edges) e.prior = sum > 0 ? e.prior / sum : 1.0f / nd.edges.size();
        t.nodes.emplace(t.leaf, std::move(nd));
        backup(t, -value[i]);
    }
}

void mcts_best(void *h, int n, const int32_t *game, const u64 *P, const u64 *O, u64 seed, int8_t *best) {
    Forest *f = (Forest *)h;
    for (int i = 0; i < n; i++) {
        const Node &nd = f->trees[game[i]].nodes.at({P[i], O[i]});
        u64 rng = seed ^ P[i] * 31 ^ O[i];
        int bn = -1, ties = 0;
        for (const Edge &e : nd.edges) {
            if (e.n > bn) { bn = e.n; best[i] = e.mv; ties = 1; }
            else if (e.n == bn && splitmix(rng) % ++ties == 0) best[i] = e.mv;
        }
    }
}
}
