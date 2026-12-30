// Does X(s) = sum 1/X(s.a), run to the end, give the game-theoretic result? (inf = won, 0 = lost, finite = drawn)
#define NO_MAIN
#include "universal.cpp"
#include <map>
#include <tuple>
typedef std::tuple<u64, u64, int> Key;
template<class G> struct Exact { std::map<Key, std::pair<double, int>> m;
    std::pair<double, int> go(const S &s) { int r; if (G::over(s, r)) return {r > 0 ? INFINITY : r < 0 ? 0.0 : 1.0, r}; const Key k{s.a, s.b, s.turn}; auto it = m.find(k); if (it != m.end()) return it->second;
        uint8_t id[256]; const int n = G::gen(s, id); double X = 0; int best = -2; for (int i = 0; i < n; i++) { auto c = go(G::next(s, id[i])); X += c.first == 0 ? INFINITY : 1 / c.first; best = std::max(best, -c.second); } return m[k] = {X, best}; }
    void report(const char *name) { go(G::start()); long bad = 0, w = 0, l = 0, d = 0; for (auto &e : m) { const double X = e.second.first; const int v = std::isinf(X) ? 1 : X == 0 ? -1 : 0; bad += v != e.second.second; (v > 0 ? w : v < 0 ? l : d)++; }
        printf("%-28s %8zu positions: won %ld lost %ld drawn %ld, disagreements with minimax: %ld\n", name, m.size(), w, l, d, bad); } };
int main() { Exact<Line<3, 3, 3, false, false>>().report("tic-tac-toe"); Exact<Line<3, 3, 3, false, true>>().report("misere tic-tac-toe"); Exact<Line<4, 4, 4, true, false>>().report("connect four 4x4"); Exact<Othello<4>>().report("othello 4x4"); Exact<Domino<4, 4>>().report("domineering 4x4"); Exact<Clobber<4, 3>>().report("clobber 4x3"); Exact<Hex<3>>().report("hex 3x3"); Exact<Break<3, 5>>().report("breakthrough 3x5"); }
