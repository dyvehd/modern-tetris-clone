// Offline human-choice features. Build separately, like onyx.cpp.
#include "search.cpp"
#include <cmath>

// A negative remaining count represents timed Survival. There is no
// finish bonus and no hidden stack at the next spawn.
static Search review_search(const int8_t *geometry, const int8_t *queue, int count,
                            int cheese, int remaining, int width, bool hold, const float *weights) {
    bool timed = remaining < 0;
    return Search{Rules(geometry), queue, count, timed ? H : remaining - cheese, timed ? 0 : 9,
                  width, false, hold, {}, weights, {}, {}, -1, nullptr};
}

// Each row starts with swap and four sorted cell indices, not a rotation:
// translated S/Z/I poses are one choice. No replay outcome enters the score.
extern "C" int intuition_choices(const int8_t *geometry, const Row *board,
        int cheese, int remaining, int hold, const int8_t *queue,
        int hold_enabled, const float *weights, float *output, int capacity) {
    Search search = review_search(geometry, queue, 3, cheese, remaining, 0, hold_enabled, weights);
    search.strategy = Strategy::Flint;
    State s{};
    std::copy_n(board, H, s.board.begin());
    while (s.top < H && !s.board[s.top]) ++s.top;
    s.cheese = cheese;
    s.hold = hold;
    if (search.stack && search.unseen) search.refill_holes = s.board.back();
    search.prepare(s);
    Columns cols(s);
    int n = 0;
    for (int swap : {0, 1}) {
        if (swap && (!hold_enabled || hold == queue[0])) continue;
        int id = swap ? (hold == empty ? queue[1] : hold) : queue[0];
        const Piece &piece = search.rules.pieces[id];
        rests(s, piece, search.rules.spawn_y, cols, [&](const Shape &shape, int x, int y) {
            State child;
            if (!search.lock(s, shape, x, y, child) || ++n > capacity) return;
            child.hold = swap ? queue[0] : hold;
            *output++ = swap;
            bool tucked = false;
            for (auto [dx, dy] : shape.cells) {
                *output++ = (y + dy) * W + x + dx;
                tucked |= (cols.occupied[x + dx] & ((uint64_t(1) << (y + dy + 2)) - 1)) != 0;
            }
            std::sort(output - 4, output);
            float cost = search.evaluate(child);
            auto features = search.features(child, cost);
            features[0] = cost;
            output = std::copy(features.begin(), features.end(), output);
            *output++ = search.packing(child);
            int clears = child.top - std::min(s.top, y + shape.top);
            *output++ = clears;
            *output++ = clears > 0;
            *output++ = child.cheese < cheese;
            *output++ = child.cheese == 0 && !search.unseen;
            int bump = 0, previous = 0;
            for (int col = 0; col < W; ++col) {
                int top = child.top;
                while (top < H - child.cheese && !(child.board[top] & (1 << col))) ++top;
                if (col) bump += std::abs(top - previous);
                previous = top;
            }
            *output++ = bump;
            // Account for consuming a preview on the first hold. No sampled draws.
            int next = queue[1 + (swap && hold == empty)];
            auto follow = search.best_drop(child, next, Columns(child));
            *output++ = follow.wins ? -1.f : std::min(50.f, follow.cost);
            *output++ = tucked;
            *output++ = (&shape - piece.shape) % piece.orientations != 0;
            *output++ = std::abs(x + shape.left - piece.spawn - piece.shape[0].left);
            *output++ = x + shape.left == 0 || x + shape.right == W - 1;
            *output++ = y + shape.top - search.rules.spawn_y;
        });
    }
    return n;
}

namespace {
using PoseKey = std::array<int8_t, 4>;
struct ReviewPly {
    float cost;
    int digs, buried, blockers;
    std::array<PoseKey, 6> line;
};
}

// Independently re-search each opening. No forecast or mid-search reveals.
// Each ply reports its own best line, not a splice of different principal lines.
extern "C" int intuition_line(const int8_t *geometry, const Row *board,
        int cheese, int remaining, int hold, const int8_t *queue, const int8_t *forced,
        const float *weights, int width, ReviewPly *out) {
    Search search = review_search(geometry, queue, 6, cheese, remaining, width, true, weights);
    search.strategy = Strategy::Flint;
    State start{};
    std::copy_n(board, H, start.board.begin());
    while (start.top < H && !start.board[start.top]) ++start.top;
    start.cheese = cheese;
    start.hold = hold;
    if (search.stack && search.unseen) search.refill_holes = start.board.back();
    search.prepare(start);
    float first_cost;
    search.root_costs = &first_cost;
    struct Edge { int parent; PoseKey pose; };
    std::array<std::vector<Edge>, 6> edges;
    // The caller supplies a reachable engine pose. Translated I/S/Z poses
    // may use a different rotation than the native landing enumerator.
    PoseKey opening;
    std::copy_n(forced, 4, opening.begin());
    auto [use, r, x0, y0] = opening;
    const int first = !use ? queue[0] : hold == empty ? queue[1] : hold;
    edges[0].push_back({0, opening});
    search.place(start, search.rules.pieces[first].shape[r], x0, y0,
                 1 + (use && hold == empty), use ? queue[0] : hold, 0);
    const int horizon = 6 - (hold == empty);
    for (int d = 0; d < horizon; ++d) {
        search.select_beam();
        // A terminal or exhausted line is not a comparable static frontier.
        if (search.win >= 0 || search.beam.empty()) return d;
        const auto &best = search.beam.front();
        auto f = search.features(best, 0);
        out[d].cost = search.evaluate(best);
        out[d].digs = cheese - best.cheese;
        out[d].buried = int(f[4]);
        out[d].blockers = int(f[7]);
        int root = best.root;
        for (int k = d; k >= 0; --k) {
            const auto &edge = edges[k][root];
            out[d].line[k] = edge.pose;
            root = edge.parent;
        }
        if (d + 1 == horizon) break;
        for (const auto &s : search.beam) {
            Columns cols(s);
            int active = queue[s.cursor];
            for (int swap : {0, 1}) {
                if (swap && s.hold == active) continue;
                bool consume = swap && s.hold == empty;
                int id = !swap ? active : consume ? queue[s.cursor + 1] : s.hold;
                const Piece &piece = search.rules.pieces[id];
                rests(s, piece, search.rules.spawn_y + s.raised, cols,
                      [&](const Shape &shape, int x, int y) {
                    PoseKey pose{int8_t(swap), int8_t(&shape - piece.shape),
                                 int8_t(x), int8_t(y - s.raised)};
                    int key = int(edges[d + 1].size());
                    edges[d + 1].push_back({s.root, pose});
                    search.place(s, shape, x, y, s.cursor + 1 + consume,
                                 swap ? active : s.hold, key);
                });
            }
        }
    }
    return horizon;
}
