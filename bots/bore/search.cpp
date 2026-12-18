// Search only. Python supplies the rules, reachable root moves and public board.
// Y increases downward; the known part of the board stays bottom-aligned.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>
#include <optional>
#if defined(__cpp_exceptions) && !defined(__wasm__)
#include <atomic>
#include <cstdlib>
#include <future>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace {
constexpr int W = 10, H = 40, full = (1 << W) - 1, empty = -1;
using Row = uint16_t;
using Grid = std::array<Row, H>;
enum class Strategy { Bore, Strata, Flint, Chisel, Basalt };

struct Pose { int r, x, y; };
struct Offset { int dx, dy; };
struct Shape {
#ifdef __wasm__
    unsigned id;
#endif
    int top = 4, bottom = -1, left = 4, right = -1;
    Row masks[W + 2][4]{};  // box x from -2 to 9
    Offset cells[4], kicks[3][6];
};
struct Piece {
    int spawn, rotations, orientations;
    Shape shape[4];
};
struct State {
    Grid board;
    int top, cheese, raised, cursor, hold, root;
    float cost, history;
    int branch; // Basalt's committed prefix
};

#ifdef __wasm__
// A visible ply is split by parent, never by root. The worker boundary
// carries values only: parent and shape indices replace Candidate pointers.
constexpr int web_width = 384, pending_layer = -3;
struct VisibleLayer {
    State start;
    float weights[11];
    int8_t queue[8];
    int count, unseen, stack, holes, moves, draws, depth, best, size;
    State parents[web_width];
};
struct ScoredLanding {
    float value;
    // x,y are biased by two, hold by one. Shape 31 marks a winning parent.
    unsigned parent:9, shape:5, x:4, y:6, cursor:3, hold:3;
    static constexpr unsigned win = 31;
};
static_assert(sizeof(ScoredLanding) == 8 && web_width <= 512);
VisibleLayer layer;
std::vector<ScoredLanding> parts[4]; // coordinator and up to three helpers
#endif

// Optional paired-board experiment. A positive depth records two states
// without changing play. At depth zero the model adjusts beam priority.
using Features = std::array<float, 24>;
struct Sample {
    Grid board;
    int cheese, raised, cursor, hold;
    float cost;
    Features features;
};
struct Pruning {
    int depth, ranks[2], captured;
    Features weights;
    Sample samples[2];
};

// Kick lists are in CW, CCW, half-turn order; O has no rotation edges.
struct Rules {
    int spawn_y;
    Piece pieces[7];
    explicit Rules(const int8_t *data) {
        spawn_y = *data++;
        for (Piece &p : pieces) {
            p.spawn = *data++;
            p.rotations = *data++;
            for (Shape &s : p.shape) {
#ifdef __wasm__
                s.id = (&p - pieces) * 4 + (&s - p.shape);
#endif
                for (int i = 0; i < 4; ++i) {
                    int dx = *data++, dy = *data++;
                    s.cells[i] = {dx, dy};
                    s.top = std::min(s.top, dy);
                    s.bottom = std::max(s.bottom, dy);
                    s.left = std::min(s.left, dx);
                    s.right = std::max(s.right, dx);
                    for (int x = std::max(-2, -dx); x + dx < W; ++x)
                        s.masks[x + 2][dy] |= 1 << (x + dx);
                }
                for (int d = 0; d < p.rotations; ++d)
                    for (int k = 0; k < (d == 2 ? 6 : 5); ++k) {
                        s.kicks[d][k].dx = *data++;
                        s.kicks[d][k].dy = *data++;
                    }
            }
            // Translated duplicates (I, S, Z) have identical lock effects,
            // but distinct SRS edges. Only deduplicate the visit, never the
            // ability to move or kick from the other orientation.
            const Shape &a = p.shape[0], &b = p.shape[2];
            p.orientations = p.rotations ? 2 : 1;
            for (int i = 0; i <= a.bottom - a.top; ++i)
                if (a.masks[2 - a.left][a.top + i] != b.masks[2 - b.left][b.top + i])
                    p.orientations = 4;
        }
    }
};

inline bool fits(const State &s, const Shape &shape, int x, int y) {
    if (x + shape.left < 0 || x + shape.right >= W ||
        y + shape.top < s.raised || y + shape.bottom >= H) return false;
    if (y + shape.bottom < s.top) return true;
    const Row *mask = shape.masks[x + 2];
    for (int i = shape.top; i <= shape.bottom; ++i)
        if (s.board[y + i] & mask[i]) return false;
    return true;
}

// Bit y+2 represents row y, leaving room for negative SRS origins.
// Transpose once per board, shared by all choices of active piece.
struct Columns {
    uint64_t occupied[W];

    explicit Columns(const State &s) {
        // Negative displacement in a forecast means the bottom rows are
        // still waiting for a refill. They are solid until then.
        const int floor = H + std::min(0, s.raised);
        std::fill_n(occupied, W, ~uint64_t(0) << (s.top + 2));
        for (int y = s.top; y < floor; ++y) {
            // Garbage is dense: toggle gaps rather than filled cells.
            for (int gaps = full ^ s.board[y]; gaps; gaps &= gaps - 1)
                occupied[__builtin_ctz(gaps)] ^= uint64_t(1) << (y + 2);
        }
    }
};

template<class Visit>
void rests(const State &s, const Piece &p, int spawn, const Columns &cols, Visit visit) {
    const bool open = spawn + 3 < s.top;
    uint64_t valid[4][W + 2]{};
    bool tuck = false;
    for (int r = 0; r < (p.rotations ? 4 : 1); ++r) {
        const Shape &shape = p.shape[r];
        uint64_t heights = (uint64_t(1) << (H + 2 - shape.bottom))
                         - (uint64_t(1) << (std::max(0, s.raised) + 2 - shape.top));
        for (int x = -shape.left; x + shape.right < W; ++x) {
            uint64_t blocked = 0;
            for (auto [dx, dy] : shape.cells) blocked |= cols.occupied[x + dx] >> dy;
            uint64_t free = heights & ~blocked;
            valid[r][x + 2] = free;
            // Each run of free heights ends at one resting pose. With
            // only one such pose per x and orientation, BFS adds nothing.
            uint64_t ends = free & ~(free >> 1);
            tuck |= (ends & (ends - 1)) != 0;
        }
    }
    auto legal = [&](int r, int x, int y) {
        return unsigned(x + 2) < W + 2 && unsigned(y + 2) < H + 2 &&
               (valid[r][x + 2] & (uint64_t(1) << (y + 2)));
    };
    auto landing = [&](int r, int x, int y) {
        // Bits past the floor are always zero, so the complement is nonzero.
        return y + __builtin_ctzll(~(valid[r][x + 2] >> (y + 2))) - 1;
    };
    if (open && !tuck) {
        for (int r = 0; r < p.orientations; ++r) {
            const Shape &shape = p.shape[r];
            for (int x = -shape.left; x + shape.right < W; ++x)
                visit(shape, x, landing(r, x, spawn));
        }
        return;
    }
    if (!legal(0, p.spawn, spawn)) return;
    uint64_t seen[4][W + 2]{};
    Pose queue[4 * (W + 2) * (H + 2)];
    int end = 0;
    auto push = [&](int r, int x, int y) {
        auto &bits = seen[r][x + 2];
        uint64_t bit = uint64_t(1) << (y + 2);
        if (!(bits & bit)) {
            bits |= bit;
            queue[end++] = {r, x, y};
        }
    };
    if (open) {
        // The entire entry band is empty. Every rotation and legal x can
        // be reached there without kicks. Begin just above the stack.
        for (int r = 0; r < (p.rotations ? 4 : 1); ++r) {
            const Shape &shape = p.shape[r];
            for (int x = -shape.left; x + shape.right < W; ++x)
                push(r, x, s.top - 4);
        }
    } else push(0, p.spawn, spawn);
    uint64_t locked[2][W]{};
    for (int head = 0; head < end; ++head) {
        auto [r, x, y] = queue[head];
        const Shape &shape = p.shape[r];
        int gy = landing(r, x, y);
        if (y != gy) push(r, x, y + 1);
        else if (p.orientations == 4) visit(shape, x, y);
        else {
            uint64_t bit = uint64_t(1) << (y + shape.top);
            auto &used = locked[r & 1][x + shape.left];
            if (!(used & bit)) visit(shape, x, y);
            used |= bit;
        }
        for (int nx : {x - 1, x + 1})
            if (legal(r, nx, y)) push(r, nx, y);
        constexpr int turns[] = {1, 3, 2};
        for (int d = 0; d < p.rotations; ++d) {
            int nr = (r + turns[d]) % 4;
            for (int k = 0; k < (d == 2 ? 6 : 5); ++k) {
                auto [dx, dy] = shape.kicks[d][k];
                if (legal(nr, x + dx, y + dy)) {
                    push(nr, x + dx, y + dy);
                    break;
                }
            }
        }
    }
}

constexpr int combo_floor = 3;
#include "fast.h"

// Nested gaps mean each connected pocket starts in a single run in
// the uppermost row. Round up per pocket: pieces cannot span gaps.
constexpr int pocket_pieces(const Row *rows, int size) {
    int needed = 0;
    for (int space = full ^ rows[0]; space; ) {
        int run = space & ~(space + (space & -space));
        int area = 0;
        for (int i = 0; i < size; ++i)
            area += __builtin_popcount(run & ~rows[i]);
        needed += (area + 3) / 4;
        space ^= run;
    }
    return needed;
}

// A ten-cell row has only 1024 possible patterns. Keep the integer
// features together; the floating-point weights still belong to the search.
struct RowFeatures {
    Row narrow;
    uint8_t cells, fragments, singles, jagged, pockets;
};
constexpr auto row_features = [] {
    std::array<RowFeatures, full + 1> rows{};
    for (int r = 0; r <= full; ++r) {
        auto &f = rows[r];
        f.narrow = ((r << 1) | 1) & ((r >> 1) | 512) & ~r;
        int space = full ^ r;
        f.cells = __builtin_popcount(space);
        f.singles = __builtin_popcount(f.narrow);
        f.jagged = __builtin_popcount((r ^ (r >> 1)) & 511);
        int runs = __builtin_popcount(space & ~(space << 1));
        f.fragments = 4 * std::max(runs, (f.cells + 3) / 4) - f.cells;
        Row row = r;
        f.pockets = pocket_pieces(&row, 1);
    }
    return rows;
}();

// Two pending rows have nested gaps: each column is empty, filled below,
// or filled in both rows. Adding the rows' base-three codes indexes all
// 3^10 possibilities without reserving a table for 2^20 arbitrary pairs.
struct PocketPairs {
    uint16_t code[full + 1]{};
    uint8_t pieces[59049];

    PocketPairs() {
        for (int r = 1; r <= full; ++r) code[r] = 3 * code[r >> 1] + (r & 1);
        for (int lower = 0; lower <= full; ++lower) {
            for (int upper = lower; ; upper = (upper - 1) & lower) {
                Row rows[] = {Row(upper), Row(lower)};
                pieces[code[upper] + code[lower]] = pocket_pieces(rows, 2);
                if (!upper) break;
            }
        }
    }
};
const PocketPairs pairs;

// Each row needs its empty cells filled by the first dig it blocks.
// Debt is the largest shortfall after allowing three cells per prior dig.
struct Deadlines {
    uint8_t first[full + 1];
#if defined(__AVX2__)
    __m256i digs, allowance;
#elif defined(__wasm_simd128__)
    v128_t digs[2], allowance[2];
#endif
#if defined(__AVX2__) || defined(__wasm_simd128__)
    static constexpr int bias = H * W;

    void prepare_lanes() {
        // A first conflict is the earliest of the individual columns'
        // first conflicts. These ten indices plus zero (buried cells)
        // cover every possible increase, even with repeated holes.
        static_assert(W < 16);
        alignas(32) uint16_t k[16]{};
        for (int x = 0; x < W; ++x) {
            int d = first[1 << x];
            if (d < H) k[x] = d;
        }
#if defined(__AVX2__)
        digs = _mm256_load_si256(reinterpret_cast<const __m256i *>(k));
        allowance = _mm256_add_epi16(_mm256_set1_epi16(bias),
                                     _mm256_mullo_epi16(digs, _mm256_set1_epi16(3)));
#else
        for (int i = 0; i < 2; ++i) {
            digs[i] = wasm_v128_load(k + 8 * i);
            allowance[i] = wasm_i16x8_mul(digs[i], wasm_i16x8_splat(3));
        }
#endif
    }
#endif
};

struct Filler {
#if defined(__AVX2__)
    __m256i required;

    void add(const Deadlines &d, int when, int cells) {
        // Accumulate cumulative demand directly. The sentinel H never
        // contributes because every lane has an earlier dig index.
        auto later = _mm256_cmpgt_epi16(_mm256_set1_epi16(when), d.digs);
        required = _mm256_add_epi16(required, _mm256_andnot_si256(later, _mm256_set1_epi16(cells)));
    }

    int debt(const Deadlines &d, int cheese) const {
        if (!cheese) return 0;
        // At most H*W cells are due, so biased slack is unsigned.
        auto slack = _mm256_sub_epi16(d.allowance, required);
        auto half = _mm_min_epu16(_mm256_castsi256_si128(slack), _mm256_extracti128_si256(slack, 1));
        return Deadlines::bias - _mm_extract_epi16(_mm_minpos_epu16(half), 0);
    }
#elif defined(__wasm_simd128__)
    v128_t required[2];

    void add(const Deadlines &d, int when, int cells) {
        for (int i = 0; i < 2; ++i) {
            auto due = wasm_i16x8_ge(d.digs[i], wasm_i16x8_splat(when));
            required[i] = wasm_i16x8_add(required[i], wasm_v128_and(due, wasm_i16x8_splat(cells)));
        }
    }

    int debt(const Deadlines &d, int cheese) const {
        if (!cheese) return 0;
        auto peak = wasm_i16x8_max(wasm_i16x8_sub(required[0], d.allowance[0]),
                                   wasm_i16x8_sub(required[1], d.allowance[1]));
        peak = wasm_i16x8_max(peak, wasm_i16x8_shuffle(peak, peak, 4,5,6,7,0,1,2,3));
        peak = wasm_i16x8_max(peak, wasm_i16x8_shuffle(peak, peak, 2,3,0,1,6,7,4,5));
        return std::max(wasm_i16x8_extract_lane(peak, 0), wasm_i16x8_extract_lane(peak, 1));
    }
#else
    uint64_t deadlines;
    uint16_t due[H + 1];

    void add(const Deadlines &, int when, int cells) {
        due[when] += cells;
        deadlines |= uint64_t(1) << when;
    }

    int debt(const Deadlines &, int cheese) const {
        int required = 0, peak = 0;
        uint64_t pending = deadlines & ((uint64_t(1) << cheese) - 1);
        for (; pending; pending &= pending - 1) {
            int k = __builtin_ctzll(pending);
            required += due[k];
            peak = std::max(peak, required - 3 * k);
        }
        return peak;
    }
#endif
};

struct Search {
    Rules rules;
    const int8_t *queue;
    int count, unseen, stack, width;
    bool refill, hold_enabled;
    // For a player row, when is its first conflict with a known dig column?
    // Index by number of visible cheese rows left and the row's ten bits.
    Deadlines deadline[H + 1];
    const float *weights;
    // Rank placements, not whole boards. The parent beam and rules stay
    // alive until selection; only shortlisted placements need rebuilding.
    struct Candidate {
        float cost, history;
        int root;
        int8_t x, y, cursor, hold;
        const State *parent;
        const Shape *shape;
    };
    std::vector<Candidate> candidates;
    std::vector<State> beam;
    int win = -1;
    float *root_costs;
    int clean_suffix = H;
    int refill_holes = 0;
    float cutoff = std::numeric_limits<float>::infinity();
    float *statistics = nullptr;
    Pruning *pruning = nullptr;
    bool adjust = false;
    int residue_limit = 1;
    Strategy strategy = Strategy::Bore;
    bool fast = false;
    std::vector<int> slots{};
    std::vector<State> next_beam{};

    // A score is independent of the path, unlike the cost used for
    // pruning. Keep a small direct-mapped table for each sampled world.
    struct CachedScore {
        uint64_t low, high;
        uint32_t tag;
        float value;
    };
    static constexpr int cache_bits = 11;
    std::vector<CachedScore> scores{};
    unsigned world_id = 0;
    bool cacheable = false;
    static constexpr float reserve[] = {1.f, .4f, .4f, -.5f, 0.f, .25f, 0.f};

    static bool order(const Candidate &a, const Candidate &b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        return a.root < b.root;
    }

    void prepare(const State &s) {
        candidates.reserve(4 * width);
        beam.reserve(width);
        next_beam.reserve(width);
        // Once the only pending row is cheese and successive holes
        // differ, every remaining transition costs exactly one pocket.
        if (s.cheese) {
            clean_suffix = H - 1;
            while (clean_suffix > H - s.cheese &&
                   s.board[clean_suffix] != s.board[clean_suffix - 1])
                --clean_suffix;
        }
        // With different consecutive single holes the only reachable
        // garbage cell is in the top row. The remaining count therefore
        // identifies the entire suffix within this world.
        cacheable = strategy == Strategy::Flint && width > 0 &&
                    clean_suffix <= H - s.cheese && H - s.cheese >= 8;
        // Widening the horizon by one row prepends a new deadline.
        std::fill_n(deadline[0].first, full + 1, H);
        for (int n = 1; n <= s.cheese; ++n) {
            int hole = full ^ s.board[H - n];
            if (__builtin_popcount(hole) != 1) cacheable = false;
            for (int m = 0; m <= full; ++m)
                deadline[n].first[m] = (hole & m) ? 0 : std::min(H, 1 + deadline[n-1].first[m]);
        }
#if defined(__AVX2__) || defined(__wasm_simd128__)
        for (int n = 0; n <= s.cheese; ++n) deadline[n].prepare_lanes();
#endif
        if (cacheable) {
            if (scores.empty()) scores.resize(1 << cache_bits);
            ++world_id;
        }
    }

    static int pocket_cost(const Row *pending, int first, int size, int slack) {
        if (first + 1 == size)
            return std::max(1, row_features[pending[first]].pockets - slack);
        if (first + 2 == size) {
            int index = pairs.code[pending[first]] + pairs.code[pending[first + 1]];
            return std::max(1, pairs.pieces[index] - slack);
        }
        return std::max(1, pocket_pieces(pending + first, size - first) - slack);
    }

    // Keep a stack of rows with nested gaps. When a new gap is covered,
    // all blockers down to it must be cleared first. The empty sentinel
    // can never conflict, even when the whole stack is popped.
    [[gnu::always_inline]] float packing(const State &s) const {
        const int tail = std::max(clean_suffix, H - s.cheese);
        Row pending[H + 1];
        pending[0] = 0;
        int size = 1, cost = 0, slack = 0;
        for (int y = s.top; y < H; ++y) {
            int gaps = full ^ s.board[y];
            int first = size;
            while (pending[first - 1] & gaps) --first;
            if (first < size) {
                cost += pocket_cost(pending, first, size, slack);
                ++slack;
                size = first;
            }
            if (y >= tail) {
                if (size == 1) return cost + H - y - 1;
                // Until the next conflict with the lowest blocker, only
                // the preceding garbage row pops (one pocket, one slack).
                int skip = std::min(H - y - 1, int(deadline[H - y - 1].first[pending[size - 1]]));
                cost += skip;
                slack += skip;
                y += skip;
            }
            pending[size++] = s.board[y];
        }
        if (refill_holes && s.cheese <= 2) {
            // Average one hypothetical row without building nine boards.
            // Each possible hole forces a suffix of blockers to clear.
            // Group holes that pop the same suffix, from bottom to top.
            int total = 0, holes = refill_holes;
            for (int i = size - 1; i > 0 && holes; --i) {
                holes &= pending[i];
                int group = holes & ~pending[i - 1];
                if (group)
                    total += __builtin_popcount(group) * pocket_cost(pending, i, size, slack);
            }
            // Subtract the normal one-pocket transition so the forecast
            // and the visible-only estimate use the same baseline.
            int choices = __builtin_popcount(refill_holes);
            return cost + float(total - choices) / choices;
        }
        return cost;
    }

    // Bottom-up features below a landing survive even when player rows
    // clear above them. A dig changes the hole deadlines, so start over.
    struct LowerRows {
        Filler filler;
        int gaps, buried, jagged, wells, last, shaft, fragments;
        int cross, vacancies, singles, doubles, urgent, second;

        template<bool blend>
        void add(int row, const Deadlines &d, int hole) {
            int conflict = d.first[row];
            const auto &f = row_features[row];
            int under = row & gaps;
            buried += __builtin_popcount(under);
            int when = under ? 0 : conflict;
            filler.add(d, when, f.cells);
            fragments += when < H ? f.fragments : 0;
            gaps |= full ^ row;
            int narrow = f.narrow;
            wells += __builtin_popcount(narrow & last & shaft);
            if constexpr (blend) {
                cross += bool(under);
                vacancies += f.cells;
                singles += f.singles;
                doubles += __builtin_popcount(narrow & last);
                bool blocker = row & hole;
                urgent += blocker ? f.cells : 0;
                second += !blocker && conflict == 1;
            }
            shaft = last;
            last = narrow;
            jagged += f.jagged;
        }
    };

    float evaluate(const State &s, const LowerRows *below = nullptr, int start = H) const {
        static constexpr LowerRows none{};
        const int base = H - s.cheese;
        const bool reuse = below && start < base;
        const auto &seed = reuse ? below[start] : none;
        // The fitted continuation value targets sustained digging. In
        // the last few rows the leftover board no longer matters.
        return strategy != Strategy::Bore && s.cheese + unseen > 7
            ? score<true>(s, seed, reuse ? start : base)
            : score<false>(s, seed, reuse ? start : base);
    }

    template<bool blend>
    float score(const State &s, const LowerRows &seed, int start) const {
        int base = H - s.cheese;
        int hole = s.cheese ? full ^ s.board[base] : 0;
        LowerRows lower = seed;
        if (start == base) lower.last = hole;
        for (int y = start - 1; y >= s.top; --y) {
            int row = s.board[y];
            lower.add<blend>(row, deadline[s.cheese], hole);
        }
        int debt = lower.filler.debt(deadline[s.cheese], s.cheese);
        // As the goal approaches, harmless leftover material is cheap.
        float runway = std::min(1.f, (s.cheese + unseen) / 7.f);
        int height = base - s.top;
        // The unplayed piece is still available after the preview runs
        // out. I can service deep shafts; O cannot dig a single-cell hole.
        float option = s.hold == empty ? 0.f : reserve[s.hold];
        float packed = packing(s);
        float cost = weights[9] * packed + weights[0] * s.cheese + weights[1] * debt + weights[2] * lower.buried
             + weights[3] * height * runway + weights[4] * lower.jagged * runway
             + weights[5] * lower.wells + weights[6] * lower.fragments - weights[10] * option
             + weights[7] * std::max(0, height + s.cheese + s.raised - 16);
        if constexpr (!blend) return cost;

        // Ridge fit to six-lock beam continuations. A blocker in the
        // lowest player row often forces a clear before the first dig.
        // An I in reserve offsets the cost of a two-cell shaft.
        int next = s.cheese > 1 ? full ^ s.board[base + 1] : 0;
        int low = height ? s.board[base - 1] : 0;
        int seen = 0, covered = 0;
        for (int y = s.top; y < base - 1; ++y) {
            seen |= s.board[y];
            covered += __builtin_popcount(seen & ~s.board[y]);
        }
        bool deep = seen & hole;
        covered += __builtin_popcount(seen & ~low);
        seen |= low;
        constexpr float held[] = {-.104f, -.246f, -.317f, .36f, .285f, -.216f, .237f};
        int adjacent = (hole << 1) | (hole >> 1);
        float future = 1.667f * s.cheese + .325f * packed
             + .054f * lower.vacancies - .573f * height + .192f * lower.jagged
             + .473f * lower.cross + .14f * covered + .16f * __builtin_popcount(seen)
             + .34f * lower.singles + .168f * lower.doubles + .039f * lower.urgent + .22f * lower.second
             + 1.196f * bool(low & hole) + .225f * deep
             - .101f * __builtin_popcount(low) - .08f * __builtin_popcount(low & adjacent)
             + .199f * bool(next & adjacent)
             + .201f * (s.cheese > 2 && (full ^ s.board[base + 2]) == hole)
             + (s.hold == empty ? 0.f : held[s.hold]) - .538f * (s.hold == 0 && lower.doubles)
             - .108f * (!(seen & hole) && s.hold != 3)
             + std::max(0, H - s.top + s.raised - 16);
        return .5f * (cost + future);
    }

    Features features(const State &s, float value) const {
        const int base = H - s.cheese;
        const int hole = s.cheese ? full ^ s.board[base] : 0;
        const int next = s.cheese > 1 ? full ^ s.board[base + 1] : 0;
        const int low = base > s.top ? s.board[base - 1] : 0;
        int seen = 0, buried = 0, holes = 0, sides = 0, blockers = 0, due = 0;
        for (int y = s.top; y < base; ++y) {
            int row = s.board[y];
            buried += __builtin_popcount(seen & ~row);
            seen |= row;
            holes += __builtin_popcount(full ^ row);
            sides += __builtin_popcount((row ^ (row >> 1)) & 511);
            blockers += bool(row & hole);
            if (row & hole) due += __builtin_popcount(full ^ row);
        }
        Features f{};
        f[0] = value - 1.8f * s.cheese;
        f[1] = s.cheese - 4;
        f[2] = base - s.top;
        f[3] = s.raised;
        f[4] = buried;
        f[5] = holes;
        f[6] = sides;
        f[7] = blockers;
        f[8] = due;
        f[9] = bool(hole & seen);
        f[10] = bool(next & seen);
        f[11] = __builtin_popcount(low);
        f[12] = __builtin_popcount(seen);
        f[13] = __builtin_popcount(low & ((hole << 1) | (hole >> 1)));
        f[14] = bool(hole & 513);
        f[15] = bool(next & ((hole << 1) | (hole >> 1)));
        f[16] = (s.cheese + unseen <= 4) ? base - s.top : 0;
        if (s.hold != empty) f[17 + s.hold] = 1.f;
        return f;
    }

    [[gnu::always_inline]] bool lock(const State &parent, const Shape &shape, int x, int y, State &s) const {
        if (y + shape.bottom < 20 + parent.raised) return false;
        s = parent;
        int top = std::min(parent.top, y + shape.top);
        int cleared = 0;
        const Row *mask = shape.masks[x + 2];
        for (int i = shape.bottom; i >= shape.top; --i) {
            int row = parent.board[y + i] | mask[i];
            if (row == full) {
                ++cleared;
                if (y + i >= H - parent.cheese) --s.cheese;
            } else s.board[y + i + cleared] = row;
        }
        if (cleared) {
            for (int i = y + shape.top - 1; i >= top; --i)
                s.board[i + cleared] = parent.board[i];
            std::fill_n(s.board.data() + top, cleared, 0);
        }
        s.top = top + cleared;
        // Unknown garbage displaces known rows but cannot earn a dig.
        // Sampled rows waiting below the field make raised negative.
        // Expose enough to reach the floor, never retract an earlier rise.
        const int target = refill || !cleared ? stack : std::min(stack, combo_floor);
        s.raised = std::max(parent.raised, std::min(unseen, target - s.cheese));
        return s.top >= s.raised;
    }

    float placement_value(const State &s, const LowerRows *below, int start) {
        const int base = H - s.cheese;
        if (!cacheable || base - s.top > 8) return evaluate(s, below, start);
        // Eight player rows fit in two words. The hash only selects a
        // slot; check both words and all score inputs before reusing it.
        uint64_t low, high;
        std::memcpy(&low, s.board.data() + base - 4, sizeof low);
        std::memcpy(&high, s.board.data() + base - 8, sizeof high);
        // Raised only enters the score through the height penalty.
        // Pack world / cheese / top / penalty / hold into 10/6/6/7/3 bits.
        unsigned risk = std::max(0, H - s.top + s.raised - 16);
        uint32_t tag = (world_id << 22) | (s.cheese << 16) | (s.top << 10)
                     | (risk << 3) | (s.hold + 1);
        size_t index = ((low ^ (high * 31) ^ tag) * 0x9e3779b97f4a7c15ULL) >> (64 - cache_bits);
        auto &entry = scores[index];
        if (entry.tag == tag && entry.low == low && entry.high == high) return entry.value;
        float value = evaluate(s, below, start);
        entry = {low, high, tag, value};
        return value;
    }

    void place(const State &parent, const Shape &shape, int x, int y,
               int cursor, int hold, int root, const LowerRows *below = nullptr) {
        State s;
        if (!lock(parent, shape, x, y, s)) return;
        s.hold = hold;
        if (!s.cheese && !unseen) {
            if (parent.cursor == 0) root_costs[root] = 0;
            if (win < 0) win = root;
            return;
        }
        if (cursor < count) {
            const Piece &next = rules.pieces[queue[cursor]];
            if (!fits(s, next.shape[0], next.spawn, rules.spawn_y + s.raised)) return;
        }
        const int unchanged = y + shape.bottom + 1;
        float value = placement_value(s, s.cheese == parent.cheese ? below : nullptr, unchanged);
#ifdef __wasm__
        if (output) {
            output->push_back({value, unsigned(&parent - layer.parents), shape.id,
                               unsigned(x + 2), unsigned(y + 2), unsigned(cursor), unsigned(hold + 1)});
            return;
        }
#endif
        if (parent.cursor == 0) root_costs[root] = value;
        s.cost = value + weights[8] * parent.history;
        s.history = value + 0.5f * parent.history;
        // Keep the correction out of history, one-ply annotations and
        // the final shortlist. Only intermediate pruning changes.
        if (adjust) {
            if (s.cost > cutoff + 2.f) return;
            const auto f = features(s, value);
            float correction = 0;
            for (size_t i = 0; i < f.size(); ++i) correction += f[i] * pruning->weights[i];
            s.cost += std::clamp(correction, -2.f, 2.f);
        }
        if (s.cost > cutoff) return;
        offer({s.cost, s.history, root, int8_t(x), int8_t(y), int8_t(cursor),
               int8_t(hold), &parent, &shape});
    }

    void offer(const Candidate &candidate) {
        candidates.push_back(candidate);
        // Bound memory and avoid copying/sorting the whole next ply.
        // No discarded position can re-enter the top 2*width.
        if (candidates.size() == size_t(4 * width)) {
            auto middle = candidates.begin() + 2 * width;
            std::nth_element(candidates.begin(), middle, candidates.end(), order);
            cutoff = middle->cost;
            candidates.resize(2 * width);
        }
    }

    void expand(const State &s) {
        Columns cols(s);
        // below[y] summarizes player rows [y, base). Both pieces and
        // all their reachable landings share this one parent scan.
        LowerRows below[H + 1];
        const int base = H - s.cheese;
        const int hole = s.cheese ? full ^ s.board[base] : 0;
        below[base] = LowerRows{};
        below[base].last = hole;
        for (int y = base - 1; y >= s.top; --y) {
            int row = s.board[y];
            below[y] = below[y + 1];
            below[y].add<true>(row, deadline[s.cheese], hole);
        }
        expand(s, false, cols, below);
        expand(s, true, cols, below);
    }

    void expand(const State &s, bool swap, const Columns &cols, const LowerRows *below) {
        int idx = s.cursor;
        if (swap && !hold_enabled) return;
        int held = s.hold;
        int active = queue[idx++];
        if (swap && active == held) return;
        if (swap) {
            if (held == empty) {
                if (idx == count) return;
                held = queue[idx++];
            }
            std::swap(active, held);
        }
        rests(s, rules.pieces[active], rules.spawn_y + s.raised, cols,
              [&](const Shape &shape, int x, int y) {
                  place(s, shape, x, y, idx, held, s.root, below);
              });
    }

    // Score the best drop without assigning any value to the piece kept
    // in reserve. This lets every possible pairing reuse the same result.
    struct Score {
        float cost = std::numeric_limits<float>::infinity();
        bool wins = false;
    };
    struct Drop : Score { State board{}; };

    // A cache belongs to one board. All possible reserve choices on that
    // board reuse the same drops. The final ply needs scores only.
    struct Leaf {
        int ready = 0;
        Score drops[7];
    };
    struct Branch {
        int ready = 0;
        Drop drops[7];
        Leaf after[7];
    };

    Drop best_drop(const State &s, int piece, const Columns &cols) const {
        Drop best;
        rests(s, rules.pieces[piece], rules.spawn_y + s.raised, cols,
              [&](const Shape &shape, int x, int y) {
                  State child;
                  if (best.wins || !lock(s, shape, x, y, child)) return;
                  if (!child.cheese && !unseen) {
                      best.wins = true;
                      return;
                  }
                  child.hold = empty;
                  float cost = evaluate(child);
                  if (cost < best.cost) {
                      best.cost = cost;
                      best.board = child;
                  }
              });
        return best;
    }

    float keeping(const Score &drop, int piece) const {
        return drop.cost - weights[10] * reserve[piece];
    }

    // Commit to a drop before revealing another draw, then discount
    // the resulting estimate back to this ply.
    template<class Cache>
    float continuation(const Drop &known, const Drop &fresh, int held, int p, int draws,
                       Cache &after_known, Cache &after_fresh, float discount) const {
        float a = keeping(known, p), b = keeping(fresh, held);
        float value = std::min(a, b);
        if (value == std::numeric_limits<float>::infinity()) return value;
        int remaining = draws ^ (1 << p);
        float future = followup(a < b ? known.board : fresh.board, a < b ? p : held,
                                remaining ? remaining : 127, a < b ? after_known : after_fresh);
        return value + discount * (future + 1.15f - value);
    }

    template<class Cache>
    float followup(const State &s, int held, int draws, Cache &cache) const {
        int missing = (draws | (1 << held)) & ~cache.ready;
        if (missing) {
            Columns cols(s);
            cache.ready |= missing;
            for (; missing; missing &= missing - 1) {
                int p = __builtin_ctz(missing);
                cache.drops[p] = best_drop(s, p, cols);
            }
        }
        const auto &known = cache.drops[held];
        if (known.wins) return 0.f;
        float total = 0.f;
        for (int q = draws; q; q &= q - 1) {
            int p = __builtin_ctz(q);
            const auto &fresh = cache.drops[p];
            if (fresh.wins) continue;
            if constexpr (std::is_same_v<Cache, Leaf>)
                total += std::min(keeping(known, p), keeping(fresh, held));
            else
                total += continuation(known, fresh, held, p, draws,
                                      cache.after[held], cache.after[p], .75f);
        }
        return total / __builtin_popcount(draws);
    }

    // After the visible beam the remaining bag fits in the preview window.
    // Keep a small beam per order, sharing each prefix across its suffixes.
    // The caller fixes the visible path before we see the second reveal.
    float residue(const State *parents, int size, int piece, int remaining) const {
        constexpr int capacity = 12;
        State next[capacity];
        int n = 0;
        for (int i = 0; i < size; ++i) {
            const auto &s = parents[i];
            // Until the first hold, the last known piece is active and
            // `piece` is the preview. Otherwise `piece` must spawn first.
            const Piece &incoming = rules.pieces[s.cursor < count ? s.hold : piece];
            if (!fits(s, incoming.shape[0], incoming.spawn, rules.spawn_y + s.raised)) continue;
            Columns cols(s);
            bool won = false;
            auto play = [&](int active, int reserve_piece) {
                rests(s, rules.pieces[active], rules.spawn_y + s.raised, cols,
                      [&](const Shape &shape, int x, int y) {
                    State child;
                    if (won || !lock(s, shape, x, y, child)) return;
                    if (!child.cheese && !unseen) {
                        won = true;
                        return;
                    }
                    child.hold = reserve_piece;
                    if (active == piece) child.cursor = count;
                    float value = evaluate(child);
                    child.cost = value + weights[8] * s.history;
                    if (n == capacity && child.cost >= next[n-1].cost) return;
                    child.history = value + .5f * s.history;
                    if (n < capacity) ++n;
                    int j = n - 1;
                    while (j && child.cost < next[j-1].cost) {
                        next[j] = next[j-1];
                        --j;
                    }
                    next[j] = child;
                });
            };
            play(piece, s.hold);
            if (!won && piece != s.hold) play(s.hold, piece);
            if (won) return 0.f;
        }
        if (!n) return std::numeric_limits<float>::infinity();
        if (remaining) {
            float total = 0.f;
            for (int q = remaining; q; q &= q - 1) {
                int p = __builtin_ctz(q);
                total += residue(next, n, p, remaining ^ (1 << p));
            }
            return 1.15f + total / __builtin_popcount(remaining);
        }
        // The next deal is from a fresh bag. Commit to a board before
        // averaging the next two draws.
        Branch cache;
        const auto &s = next[0];
        float future = followup(s, s.hold, 127, cache);
        return 1.15f + .12f * s.cost + .88f * (future + 1.15f);
    }

    int expected(int draws, int n_moves, int fallback) const {
        // After the next reveal we can change all but the first move.
        // Minimize per draw within each root, then average across draws.
        const bool extend = residue_limit > 1 && __builtin_popcount(draws) <= residue_limit;
        size_t limit = std::min<size_t>(32, beam.size());
        if (std::all_of(beam.begin(), beam.begin() + limit,
                        [fallback](const State &s) { return s.root == fallback; }))
            limit = 0;
        if (!limit && unseen) return fallback;
        std::vector<std::array<float, 7>> losses(limit ? n_moves : 0);
        for (auto &row : losses) row.fill(std::numeric_limits<float>::infinity());
        float best = std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < beam.size(); ++i) {
            const State &s = beam[i];
            // Beyond the rollout shortlist only a guaranteed finish can
            // change the move. One piece cannot fill two consecutive
            // single-cell garbage holes in different columns.
            if (i >= limit) {
                if (unseen) break;
                if (s.cheese > 1 && H - s.cheese >= clean_suffix) continue;
            }
            int known = s.cursor < count ? queue[s.cursor] : s.hold;
            if (known == empty || s.top < rules.spawn_y + s.raised + 2) continue;
            Columns cols(s);
            Drop visible = best_drop(s, known, cols);
            if (visible.wins) return s.root;
            if (i >= limit) continue;
            float total = 0.f;
            Branch after_reserve;
            for (int p = 0; p < 7; ++p) {
                if (!(draws & (1 << p))) continue;
                float value;
                if (extend) {
                    State start = s;
                    start.hold = known;
                    value = residue(&start, 1, p, draws ^ (1 << p));
                } else {
                    Drop fresh = p == known ? visible : best_drop(s, p, cols);
                    Branch after_draw;
                    value = fresh.wins ? -1.f :
                        continuation(visible, fresh, known, p, draws, after_reserve,
                                     p == known ? after_reserve : after_draw, .82f);
                }
                auto &loss = losses[s.root][p];
                loss = std::min(loss, value + .12f * s.cost);
                total += loss;
            }
            if (total < best) {
                best = total;
                fallback = s.root;
            }
        }
        // Only compare roots that actually reached the rollout shortlist.
        // Earlier returns (including proven finishes) leave no challengers.
        if (statistics && limit) {
            for (size_t i = 0; i < limit; ++i) {
                const auto &s = beam[i];
                float *out = statistics + 4 * s.root;
                if (out[0]++ != 0) continue;
                out[1] = s.cost;
                float low = std::numeric_limits<float>::infinity(), high = -low;
                for (int q = draws; q; q &= q - 1) {
                    float loss = losses[s.root][__builtin_ctz(q)];
                    out[2] += loss;
                    low = std::min(low, loss);
                    high = std::max(high, loss);
                }
                out[2] /= __builtin_popcount(draws);
                out[3] = high - low;
            }
        }
        return fallback;
    }

    void select_beam() {
        // Keep the best history for each transposition, including hold.
        size_t limit = std::min(candidates.size(), size_t(width) * 2);
        if (limit < candidates.size())
            std::nth_element(candidates.begin(), candidates.begin() + limit, candidates.end(), order);
        std::sort(candidates.begin(), candidates.begin() + limit, order);
        next_beam.clear();
        slots.assign(4 * width, -1);
        for (size_t i = 0; i < limit && int(next_beam.size()) < width; ++i) {
            const Candidate &c = candidates[i];
            State s;
            lock(*c.parent, *c.shape, c.x, c.y, s);
            s.hold = c.hold;
            s.cursor = c.cursor;
            uint32_t h = (s.hold + 1) * 31 + s.cursor;
            for (int j = s.top; j < H - s.cheese; ++j) h = h * 16777619u ^ s.board[j];
            size_t pos = h % slots.size();
            while (slots[pos] >= 0) {
                const auto &b = next_beam[slots[pos]];
                if (s.hold == b.hold && s.cursor == b.cursor && s.cheese == b.cheese &&
                    s.raised == b.raised && s.board == b.board) break;
                pos = (pos + 1) % slots.size();
            }
            if (slots[pos] < 0) {
                slots[pos] = int(next_beam.size());
                s.cost = c.cost;
                s.history = c.history;
                s.root = c.root;
                next_beam.push_back(s);
            }
        }
        candidates.clear();
        beam.swap(next_beam);
        cutoff = std::numeric_limits<float>::infinity();
    }

    void forecast_ply() {
        for (const auto &s : beam) {
            expand(s);
            if (win >= 0) break;
        }
        select_beam();
    }

    static constexpr int forecast_depth = 10, root_limit = 4, tip_limit = 80;
    static constexpr int openings = 8, replies = 4;
    static_assert(openings * replies <= std::numeric_limits<unsigned>::digits);
    struct Plan {
        int root, size = 0;
        const State *tips[tip_limit];
    };
    using LineCosts = std::array<float, forecast_depth>;
    struct Trial {
        State world;
        int8_t future[forecast_depth + 1];
        int holes;
        std::array<LineCosts, root_limit> costs;
    };

    struct Horizon {
        const int8_t *visible;
        int visible_count, extra, depth, n;
        const Plan *plans;

        void seed(std::vector<State> &out, const State &world, const State &tip) const {
            if (tip.top < extra) return;
            State s = tip;
            if (extra) {
                s.top -= extra;
                s.raised -= extra;
                s.cheese += extra;
                std::copy(tip.board.begin() + tip.top, tip.board.end(), s.board.begin() + s.top);
                std::copy_n(world.board.end() - extra, extra, s.board.end() - extra);
            }
            if (s.cursor < visible_count) s.hold = visible[s.cursor];
            s.cursor = 1;
            s.history = 0;
            out.push_back(s);
        }

        void operator()(Search &search, Trial &trial) const {
            search.queue = trial.future;
            search.refill_holes = trial.holes;
            if (extra) search.prepare(trial.world);
            for (int k = 0; k < n; ++k) {
                search.beam.clear();
                for (int i = 0; i < plans[k].size; ++i)
                    seed(search.beam, trial.world, *plans[k].tips[i]);
                search.rollout(trial.costs[k], depth);
            }
        }

        void vote(const Trial &trial, std::vector<float> &votes) const {
            // Compare at equal depths. Cap the loss from one bad
            // sample and give later, better-informed plies more say.
            const auto &costs = trial.costs;
            for (int d = 0; d < depth; ++d) {
                float best = costs[0][d];
                for (int k = 1; k < n; ++k) best = std::min(best, costs[k][d]);
                for (int k = 0; k < n; ++k)
                    votes[plans[k].root] += (1.f + .24f * d)
                        * std::max(0.f, 4.f + best - costs[k][d]);
            }
        }
    };

#ifdef __wasm__
    // Workers have independent memories. Send only value data, never
    // pointers into the visible search or the coordinator's allocator.
    struct Batch {
        State start;
        int8_t visible[8];
        float weights[11];
        int count, extra, depth, unseen, stack, n, trials, moves, fallback;
        int sizes[root_limit];
        State tips[root_limit][48];
        Trial samples[15]; // 12 rounded up to a multiple of 1..7 draws

        Horizon horizon(Plan *plans) const {
            for (int k = 0; k < n; ++k) {
                plans[k].root = tips[k][0].root;
                plans[k].size = sizes[k];
                for (int i = 0; i < sizes[k]; ++i) plans[k].tips[i] = &tips[k][i];
            }
            return {visible, count, extra, depth, n, plans};
        }
    };
    static Batch batch;
    static bool split;
    std::vector<ScoredLanding> *output = nullptr;
#endif

    // Complete a separate rollout for one first move. The history term
    // helps prune paths, but shouldn't dominate comparisons across moves.
    void rollout(LineCosts &costs, int depth) {
        win = -1;
        for (int d = 0; d < depth; ++d) {
            forecast_ply();
            if (win >= 0 || beam.empty()) {
                // An earlier finish saves one lock per subsequent ply.
                for (int e = d; e < depth; ++e)
                    costs[e] = win >= 0 ? float(d - e) : 1000.f;
                return;
            }
            const State &s = beam.front();
            costs[d] = .78f * evaluate(s) + .22f * s.cost;
        }
    }

#if defined(__cpp_exceptions) && !defined(__wasm__)
    // Each worker owns its beams, deadlines and score cache. Only the
    // visible tips and rules are shared; trials write disjoint results.
    template<class Play>
    void parallel_trials(int threads, std::vector<Trial> &batch, const State &start,
                         int extra, Play play) {
        std::atomic<size_t> next{0};
        auto take = [&](Search &search) {
            for (;;) {
                size_t t = next.fetch_add(1, std::memory_order_relaxed);
                if (t >= batch.size()) return;
                play(search, batch[t]);
            }
        };
        std::vector<std::future<void>> workers;
        workers.reserve(threads - 1);
        for (int i = 1; i < threads; ++i) {
            workers.push_back(std::async([&] {
                Search local{rules, nullptr, count, unseen, stack, width,
                             refill, hold_enabled, {}, weights, {}, {}, -1, nullptr};
                local.strategy = Strategy::Flint;
                if (!extra) local.prepare(start);
                take(local);
            }));
        }
        take(*this);
        for (auto &worker : workers) worker.get();
    }
#endif

    // Strata lets all moves compete in a single beam. Flint reserves a
    // beam for each shortlisted move under the same draws and refills.
    int forecast(const State &start, int draws, int n_moves, int fallback) {
        if (!unseen) {
            for (const auto &s : beam) {
                if (s.cheese > 1 && H - s.cheese >= clean_suffix) continue;
                int known = s.cursor < count ? queue[s.cursor] : s.hold;
                if (best_drop(s, known, Columns(s)).wins) return s.root;
            }
        }
        const bool separate = strategy != Strategy::Strata;
        const bool racing = strategy == Strategy::Chisel;
        const int depth = fast ? forecast_depth : racing ? 8 : separate ? 6 : 5;
        std::vector<State> tips;
        tips.swap(beam);
        Plan plans[openings]{};
        int branches[openings][replies]{}, used[openings]{};
        unsigned masks[openings][tip_limit]{};
        const bool closing = fast && start.cheese + unseen <= 20;
        int n = 0;
        if (separate) {
            // Take distinct openings, then the best tips within each.
            for (const auto &s : tips) {
                int k = 0;
                while (k < n && plans[k].root != s.root) ++k;
                if (k == (fast ? openings : root_limit)) continue;
                if (k == n) plans[n++].root = s.root;
                auto &plan = plans[k];
                if (plan.size >= (fast || racing ? tip_limit : 48)) continue;
                if (fast) {
                    int j = 0;
                    while (j < used[k] && branches[k][j] != s.branch) ++j;
                    if (j == replies) continue;
                    if (j == used[k]) branches[k][used[k]++] = s.branch;
                    masks[k][plan.size] = 1u << (replies * k + j);
                }
                plan.tips[plan.size++] = &s;
            }
            if (racing && n == 1) return plans[0].root;
        }
        const int initial_holes = refill_holes;
        const int extra = refill_holes ? std::min(depth, unseen) : 0;
        unseen -= extra;
        const int choices = __builtin_popcount(draws);
        // In the last 20 lines, sample complete cycles of the two next deals.
        const int cycle = closing ? choices * (choices == 1 ? 7 : choices - 1) : choices;
        const int trials = ((fast ? 18 : 12) + cycle - 1) / cycle * cycle;
        std::vector<float> votes(n_moves);
        std::vector<int> counted(separate ? 0 : n_moves);
        uint32_t random = 0x8a5cd789u;
        auto pick = [&](int mask) {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            int index = random % __builtin_popcount(mask);
            while (index--) mask &= mask - 1;
            return __builtin_ctz(mask);
        };
        int first = draws;
        const auto *visible = queue;
        const int visible_count = count;
        count = depth + 1;
        width = separate ? 24 : 40;
        std::optional<fastdig::Beam> solver;
        if (fast) {
            solver.emplace(rules, unseen ? 224 : 480);
            solver->terminal = !unseen;
            if (!extra) solver->prepare(start);
        }
        int second[7]{};
        float conditional[7][openings * replies]{};
        auto sample = [&](Trial &trial) {
            auto &future = trial.future;
            auto &world = trial.world;
            // Stratify the first deal exactly; sample the rest without
            // replacement. Index zero is reserved for the visible prefix.
            if (!first) first = draws;
            future[1] = pick(first);
            first ^= 1 << future[1];
            int bag = draws ^ (1 << future[1]);
            for (int i = 2; i <= depth; ++i) {
                if (!bag) bag = 127;
                if (fast && i == 2) {
                    // For each first reveal exhaust the second deals before repeating.
                    auto &remaining = second[future[1]];
                    if (!remaining) remaining = bag;
                    future[i] = pick(remaining);
                    remaining ^= 1 << future[i];
                    bag ^= 1 << future[i];
                    continue;
                }
                future[i] = pick(bag);
                bag ^= 1 << future[i];
            }
            // Bottom-align the same hypothetical holes under every tip.
            // Subtract their height from displacement, preserving spawn
            // and refill timing, including combos that defer the refill.
            trial.holes = initial_holes;
            world.cheese = start.cheese + extra;
            if (extra) {
                std::copy_n(start.board.end() - start.cheese, start.cheese,
                            world.board.end() - world.cheese);
                int mask = initial_holes;
                for (int i = H - extra; i < H; ++i)
                    world.board[i] = mask = full ^ (1 << pick(mask));
                trial.holes = unseen ? mask : 0;
            }
        };
        Horizon play{visible, visible_count, extra, depth, n, plans};
        auto winner = [&] {
            for (int i = 0; i < n_moves; ++i)
                if (votes[i] > votes[fallback]) fallback = i;
            return fallback;
        };
#ifdef __wasm__
        if (split && strategy == Strategy::Flint) {
            batch.start = start;
            batch.count = visible_count;
            std::copy_n(visible, visible_count, batch.visible);
            std::copy_n(weights, 11, batch.weights);
            batch.extra = extra;
            batch.depth = depth;
            batch.unseen = unseen;
            batch.stack = stack;
            batch.n = n;
            batch.trials = trials;
            batch.moves = n_moves;
            batch.fallback = fallback;
            for (int k = 0; k < n; ++k) {
                batch.sizes[k] = plans[k].size;
                for (int i = 0; i < plans[k].size; ++i) batch.tips[k][i] = *plans[k].tips[i];
            }
            for (int t = 0; t < trials; ++t) sample(batch.samples[t]);
            return -trials;
        }
#endif
#if defined(__cpp_exceptions) && !defined(__wasm__)
        if (strategy == Strategy::Flint) {
            const char *setting = std::getenv("FLINT_THREADS");
            long threads = setting ? std::strtol(setting, nullptr, 10) : 1;
            if (threads > 1) {
                // Preserve both the RNG stream and floating-point addition
                // order, regardless of which trial finishes first.
                std::vector<Trial> batch(trials);
                for (auto &trial : batch) sample(trial);
                parallel_trials(std::min<long>(threads, trials), batch, start, extra, play);
                for (const auto &trial : batch) play.vote(trial, votes);
                return winner();
            }
        }
#endif
        Trial trial{};
        for (int t = 0; t < trials; ++t) {
            if (racing) {
                // Spend the widest beams only on close calls. All surviving
                // openings have seen exactly the same worlds and budgets.
                width = t < 4 ? 16 : t < 8 ? 28 : 48;
                if (t == 4 || t == 8) {
                    std::sort(plans, plans + n, [&](const Plan &a, const Plan &b) {
                        if (votes[a.root] != votes[b.root]) return votes[a.root] > votes[b.root];
                        return a.root < b.root;
                    });
                    n = std::min(n, t == 4 ? 3 : 2);
                    float gap = votes[plans[0].root] - votes[plans[1].root];
                    if (gap > (t == 4 ? 96.f : 125.f)) return plans[0].root;
                }
            }
            sample(trial);
            if (separate && !fast) {
                play(*this, trial);
                play.vote(trial, votes);
                continue;
            }
            const auto &future = trial.future;
            queue = future;
            refill_holes = trial.holes;
            if (extra) {
                if (fast) solver->prepare(trial.world);
                else prepare(trial.world);
            }
            if (fast) {
                solver->front.clear();
                for (int k = 0; k < n; ++k) {
                    for (int i = 0; i < plans[k].size; ++i) {
                        const auto &s = *plans[k].tips[i];
                        int reserve = s.cursor < visible_count ? visible[s.cursor] : s.hold;
                        solver->seed(s, extra, reserve, masks[k][i]);
                    }
                }
                int firstWin = -1;
                unsigned finished = 0, paid = 0;
                for (int d = 0; d < depth; ++d) {
                    solver->width = unseen ? (d < 2 ? 224 : 160) : 480;
                    solver->advance(future[d + 1]);
                    if (solver->wins && firstWin < 0) firstWin = d;
                    if (firstWin >= 0) {
                        // A win earns one vote for every lock it saves,
                        // up to a three-lock margin over other replies.
                        unsigned won = solver->wins & ~finished;
                        finished |= won;
                        float bonus = 12.f * (3 + firstWin - d);
                        for (; won; won &= won - 1) {
                            int branch = __builtin_ctz(won);
                            int root = branch / replies;
                            conditional[future[1]][branch] += bonus;
                            if (!(paid & (1u << root))) votes[plans[root].root] += .4f * bonus;
                            paid |= 1u << root;
                        }
                        if (d >= firstWin + 2 || solver->front.empty()) break;
                        continue;
                    }
                    // The first occurrence in score order is the best surviving
                    // plan for that prefix. A merged position can back several.
                    unsigned pending = ~0u, unscored = (1u << n) - 1;
                    for (const auto &b : solver->front) {
                        unsigned supported = b.roots & pending;
                        pending ^= supported;
                        if (!supported) continue;
                        float diff = b.score - solver->front[0].score;
                        float merit = (1.f + .4f * d) * std::exp(-.8f * diff);
                        for (; supported; supported &= supported - 1) {
                            int branch = __builtin_ctz(supported);
                            conditional[future[1]][branch] += merit;
                            int root = branch / replies;
                            if (unscored & (1u << root)) votes[plans[root].root] += .4f * merit;
                            unscored &= ~(1u << root);
                        }
                        if (!pending) break;
                    }
                }
                continue;
            }
            beam.clear();
            for (const auto &tip : tips) {
                if (beam.size() >= 96) break;
                play.seed(beam, trial.world, tip);
            }
            win = -1;
            for (int d = 1; d <= depth; ++d) {
                forecast_ply();
                if (win >= 0) {
                    votes[win] += depth - d + 2;
                    break;
                }
                if (beam.empty()) break;
                // Score the best continuation per root at each horizon.
                // Censor pruned alternatives instead of infinite loss.
                int stamp = t * depth + d;
                for (const auto &s : beam) {
                    if (counted[s.root] == stamp) continue;
                    counted[s.root] = stamp;
                    votes[s.root] += std::exp(beam.front().cost - s.cost);
                }
            }
        }
        // Choose a single second move per first reveal. The remaining vote
        // rewards the best plan per world to soften the effect of pruning.
        if (fast) for (const auto &scenario : conditional) {
            for (int k = 0; k < n; ++k) {
                auto first = scenario + replies * k;
                votes[plans[k].root] += .6f * *std::max_element(first, first + replies);
            }
        }
        return winner();
    }

    // A global beam often reaches the same position via two openings
    // and drops one of them. Re-search the visible moves independently
    // for the leading openings, before dealing any hypothetical pieces.
    void rebuild(const std::vector<State> &openings, int horizon) {
        int roots[root_limit], n = 0;
        for (const State &tip : beam) {
            if (std::find(roots, roots + n, tip.root) != roots + n) continue;
            roots[n++] = tip.root;
            if (n == root_limit) break;
        }
        width = std::max(1, width / 2);
        std::vector<State> rebuilt;
        rebuilt.reserve(n * std::min(width, tip_limit));
        for (int i = 0; i < n; ++i) {
            const auto opening = std::find_if(openings.begin(), openings.end(),
                [&](const State &s) { return s.root == roots[i]; });
            beam.assign(1, *opening);
            for (int d = 1; d < horizon && !beam.empty(); ++d) forecast_ply();
            rebuilt.insert(rebuilt.end(), beam.begin(), beam.begin() + std::min<int>(beam.size(), tip_limit));
        }
        beam.swap(rebuilt);
    }

    int run(State &start, const int8_t *moves, int n_moves, int draws) {
        prepare(start);
        fast = strategy == Strategy::Basalt && stack == 9 && !refill && (refill_holes || !unseen) &&
               clean_suffix <= H - start.cheese;
        if (fast && start.cheese + unseen <= 10) width = std::min(65536, 3 * width);
        for (int m = 0; m < n_moves; ++m, moves += 4) {
            int swap = moves[0], r = moves[1], x = moves[2], y = moves[3];
            root_costs[m] = 1000.f; // immediate top-out unless place succeeds
            int p = swap ? (start.hold == empty ? queue[1] : start.hold) : queue[0];
            place(start, rules.pieces[p].shape[r], x, y, 1 + (swap && start.hold == empty),
                  swap ? queue[0] : start.hold, m);
        }
#ifdef __wasm__
        if (split && strategy == Strategy::Flint && width == web_width) {
            layer.start = start;
            std::copy_n(weights, 11, layer.weights);
            std::copy_n(queue, count, layer.queue);
            layer.count = count;
            layer.unseen = unseen;
            layer.stack = stack;
            layer.holes = refill_holes;
            layer.moves = n_moves;
            layer.draws = draws;
        }
#endif
        return deepen(start, n_moves, draws, 1, -1);
    }

    int deepen(const State &start, int n_moves, int draws, int depth, int best) {
        const int horizon = std::max(1, count - (start.hold == empty && hold_enabled));
        auto better = [](const Candidate &a, const Candidate &b) { return a.cost < b.cost; };
        std::vector<State> openings;
        const bool recheck = strategy == Strategy::Chisel && unseen && start.cheese + unseen > 15
                          && horizon > 2 && hold_enabled;
        for (; ; ++depth) {
            if (win >= 0) return win; // first winning ply minimizes pieces
            if (candidates.empty()) return best;
            best = std::min_element(candidates.begin(), candidates.end(), better)->root;
            if (depth == horizon && (!hold_enabled || (count == 1 && start.hold == empty))) return best;
            select_beam();
            if (fast && depth == 2)
                for (size_t i = 0; i < beam.size(); ++i) beam[i].branch = int(i);
            if (pruning && pruning->depth == depth && beam.size() >= 2) {
                for (int i = 0; i < 2; ++i) {
                    const State &s = beam[pruning->ranks[i] % beam.size()];
                    pruning->samples[i] = {s.board, s.cheese, s.raised, s.cursor,
                                           s.hold, s.cost, features(s, evaluate(s))};
                }
                pruning->captured = 1;
            }
            // No descendant can change the action once all roots agree.
            if (std::all_of(beam.begin(), beam.end(), [best](const State &s) { return s.root == best; }))
                return best;
            if (recheck && depth == 1) openings = beam;
            if (recheck && depth == horizon) {
                rebuild(openings, horizon);
                if (beam.empty()) return best;
            }
            if (depth == horizon)
                return strategy == Strategy::Bore ? expected(draws, n_moves, best)
                                                  : forecast(start, draws, n_moves, best);
#ifdef __wasm__
            // Small plies (in particular the opening) cost less locally
            // than a round trip to the worker pool.
            if (split && strategy == Strategy::Flint && width == web_width && beam.size() >= web_width / 2) {
                layer.depth = depth;
                layer.best = best;
                layer.size = beam.size();
                std::copy(beam.begin(), beam.end(), layer.parents);
                return pending_layer;
            }
#endif
            adjust = pruning && !pruning->depth && depth + 1 < horizon;
            for (const auto &s : beam) {
                expand(s);
                if (win >= 0) return win;
            }
        }
    }
};
} // namespace

#ifdef __wasm__
Search::Batch Search::batch{};
bool Search::split = false;

extern "C" int layer_data() { return reinterpret_cast<int>(&layer); }
extern "C" int layer_size() { return layer.size; }
extern "C" int layer_end(int end) { return reinterpret_cast<int>(layer.parents + end); }

// A negative size borrows a completed partition; otherwise reserve its
// destination before JS obtains a view of the (possibly grown) memory.
extern "C" int layer_part(int lane, int bytes) {
    auto &part = parts[lane];
    if (bytes >= 0) part.resize(bytes / sizeof(ScoredLanding));
    return reinterpret_cast<int>(part.data());
}

static Search layer_search(const int8_t *rules) {
    Search s{Rules(rules), layer.queue, layer.count, layer.unseen, layer.stack, web_width,
             false, true, {}, layer.weights, {}, {}, -1, nullptr};
    s.strategy = Strategy::Flint;
    s.refill_holes = layer.holes;
    s.prepare(layer.start);
    return s;
}

extern "C" int layer_expand(const int8_t *rules, int lane, int first, int end) {
    Search s = layer_search(rules);
    auto &out = parts[lane];
    out.clear();
    s.output = &out;
    for (int p = first; p < end; ++p) {
        s.expand(layer.parents[p]);
        if (s.win >= 0) {
            out.push_back({0.f, unsigned(p), ScoredLanding::win, 0, 0, 0, 0});
            break;
        }
    }
    return out.size() * sizeof(ScoredLanding);
}

extern "C" int layer_merge(const int8_t *rules, int lanes) {
    Search s = layer_search(rules);
    // Replay in serial visitation order, including the original cutoffs.
    // Local shortlists would change ties, transpositions and the first win.
    for (int lane = 0; lane < lanes; ++lane) {
        for (const auto &m : parts[lane]) {
            const State &p = layer.parents[m.parent];
            if (m.shape == ScoredLanding::win) return p.root;
            float cost = m.value + s.weights[8] * p.history;
            if (cost > s.cutoff) continue;
            const Shape &shape = s.rules.pieces[m.shape / 4].shape[m.shape % 4];
            s.offer({cost, m.value + .5f * p.history, p.root, int8_t(m.x - 2), int8_t(m.y - 2),
                     int8_t(m.cursor), int8_t(m.hold - 1), &p, &shape});
        }
    }
    return s.deepen(layer.start, layer.moves, layer.draws, layer.depth + 1, layer.best);
}

extern "C" int flint_batch(int split) {
    Search::split = split;
    return reinterpret_cast<int>(&Search::batch);
}

extern "C" int flint_offset(int trial) {
    return reinterpret_cast<int>(Search::batch.samples + trial);
}

extern "C" void flint_run(const int8_t *rules, int first, int end) {
    auto &b = Search::batch;
    Search search{Rules(rules), nullptr, b.depth + 1, b.unseen, b.stack, 24,
                  false, true, {}, b.weights, {}, {}, -1, nullptr};
    search.strategy = Strategy::Flint;
    if (!b.extra) search.prepare(b.start);
    Search::Plan plans[Search::root_limit];
    auto play = b.horizon(plans);
    for (int i = first; i < end; ++i) play(search, b.samples[i]);
}

extern "C" int flint_finish() {
    auto &b = Search::batch;
    Search::Plan plans[Search::root_limit];
    auto play = b.horizon(plans);
    std::vector<float> votes(b.moves);
    for (int i = 0; i < b.trials; ++i) play.vote(b.samples[i], votes);
    int best = b.fallback;
    for (int i = 0; i < b.moves; ++i)
        if (votes[i] > votes[best]) best = i;
    return best;
}
#endif

extern "C" int bore_search_basalt(const int8_t *rules, const Row *rows, const int8_t *queue,
                                int count, int hold, int hold_enabled, int cheese, int remaining,
                                int stack, int refill, const int8_t *moves, int n_moves,
                                int width, const float *weights, float *root_costs,
                                int draws, int always_change_hole, float *statistics,
                                Pruning *pruning, int residue_limit, int strategy) {
#if defined(__cpp_exceptions)
    try {
#endif
        Search search{Rules(rules), queue, count, remaining - cheese, stack, width,
                      bool(refill), bool(hold_enabled), {}, weights, {}, {}, -1, root_costs};
        search.statistics = statistics;
        search.pruning = pruning;
        search.residue_limit = residue_limit;
        search.strategy = static_cast<Strategy>(strategy);
        // At 100% messiness, exclude the bottom visible hole. If the
        // stack is empty there is no public anchor. Keep the distribution
        // fixed even when a simulated move clears the last visible row.
        // Survival has no spawn refill. Plan on the current field until
        // the next timed rise exposes its hole and triggers a new search.
        if (stack && always_change_hole && remaining > cheese)
            search.refill_holes = cheese ? rows[H - 1] : full;
        State start{};
        std::copy_n(rows, H, start.board.begin());
        while (start.top < H && !rows[start.top]) ++start.top;
        start.hold = hold;
        start.cheese = cheese;
        return search.run(start, moves, n_moves, draws);
#if defined(__cpp_exceptions)
    } catch (const std::bad_alloc &) {
        return -2;
    }
#endif
}
