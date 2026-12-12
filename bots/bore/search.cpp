// Search only. Python supplies the rules, reachable root moves and public board.
// Y increases downward; the known part of the board stays bottom-aligned.
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace {
constexpr int W = 10, H = 40, full = (1 << W) - 1, empty = -1;
using Row = uint16_t;
using Grid = std::array<Row, H>;

struct Pose { int r, x, y; };
struct Offset { int dx, dy; };
struct Shape {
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
        std::fill_n(occupied, W, ~uint64_t(0) << (s.top + 2));
        for (int y = s.top; y < H; ++y) {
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
                         - (uint64_t(1) << (s.raised + 2 - shape.top));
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
        // be reached there without kicks. Start BFS at the sonic drops.
        for (int r = 0; r < (p.rotations ? 4 : 1); ++r) {
            const Shape &shape = p.shape[r];
            for (int x = -shape.left; x + shape.right < W; ++x)
                push(r, x, landing(r, x, spawn));
        }
    } else push(0, p.spawn, spawn);
    uint64_t locked[2][W]{};
    for (int head = 0; head < end; ++head) {
        auto [r, x, y] = queue[head];
        const Shape &shape = p.shape[r];
        int gy = landing(r, x, y);
        if (y != gy) push(r, x, gy);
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

struct Search {
    Rules rules;
    const int8_t *queue;
    int count, unseen, stack, width;
    bool refill, hold_enabled;
    // For a player row, when is its first conflict with a known dig column?
    // Index by number of visible cheese rows left and the row's ten bits.
    uint8_t deadline[H + 1][full + 1];
    const float *weights;
    std::vector<State> candidates, beam;
    int win = -1;
    float *root_costs;
    int clean_suffix = H;
    int refill_holes = 0;
    float cutoff = std::numeric_limits<float>::infinity();
    static constexpr float reserve[] = {1.f, .4f, .4f, -.5f, 0.f, .25f, 0.f};

    static bool order(const State &a, const State &b) {
        if (a.cost != b.cost) return a.cost < b.cost;
        return a.root < b.root;
    }

    void prepare(const State &s) {
        candidates.reserve(4 * width);
        beam.reserve(width);
        // Once the only pending row is cheese and successive holes
        // differ, every remaining transition costs exactly one pocket.
        if (s.cheese) {
            clean_suffix = H - 1;
            while (clean_suffix > H - s.cheese &&
                   s.board[clean_suffix] != s.board[clean_suffix - 1])
                --clean_suffix;
        }
        // Widening the horizon by one row prepends a new deadline.
        std::fill_n(deadline[0], full + 1, H);
        for (int n = 1; n <= s.cheese; ++n) {
            int hole = full ^ s.board[H - n];
            for (int m = 0; m <= full; ++m)
                deadline[n][m] = (hole & m) ? 0 : std::min(H, 1 + deadline[n-1][m]);
        }
    }

    static int pocket_cost(const Row *pending, int first, int size, int slack) {
        int needed = 0;
        int space = full ^ pending[first];
        while (space) {
            int low = space & -space;
            int run = space & ~(space + low);
            int area = 0;
            for (int i = first; i < size; ++i)
                area += __builtin_popcount(run & ~pending[i]);
            needed += (area + 3) / 4;
            space ^= run;
        }
        return std::max(1, needed - slack);
    }

    // Keep a stack of rows with nested gaps. When a new gap is covered,
    // all blockers down to it must be cleared first. Inside that band each
    // connected pocket starts in the widest (uppermost) row. Even in the
    // relaxed packing problem a piece cannot fill two separate pockets.
    float packing(const State &s) const {
        const int tail = std::max(clean_suffix, H - s.cheese);
        Row pending[H];
        int size = 0, cost = 0, slack = 0;
        for (int y = s.top; y < H; ++y) {
            int gaps = full ^ s.board[y];
            int first = size;
            while (first && (pending[first - 1] & gaps)) --first;
            if (first < size) {
                cost += pocket_cost(pending, first, size, slack);
                ++slack;
                size = first;
            }
            pending[size++] = s.board[y];
            if (y >= tail && size == 1) return cost + H - y - 1;
        }
        if (refill_holes && s.cheese <= 2) {
            // Average one hypothetical row without building nine boards.
            // Each possible hole forces a suffix of blockers to clear.
            // Group holes that pop the same suffix, from bottom to top.
            int total = 0, holes = refill_holes;
            for (int i = size - 1; i >= 0 && holes; --i) {
                holes &= pending[i];
                int group = i ? holes & ~pending[i - 1] : holes;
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

    float evaluate(const State &s) const {
        // Clearing one garbage hole leaves up to three cells to pay for
        // player rows. A row covering hole k must be dealt with before that
        // dig. Estimate how many filler cells cannot be paid for in time.
        int due[H + 1]{};
        int gaps = 0, buried = 0, jagged = 0, wells = 0, shaft = 0;
        int last = s.cheese ? full ^ s.board[H - s.cheese] : 0;
        int fragments = 0;
        int base = H - s.cheese;
        for (int y = base - 1; y >= s.top; --y) {
            int row = s.board[y];
            int when = deadline[s.cheese][row];
            int under = row & gaps;
            if (under) {
                buried += __builtin_popcount(under);
                when = 0;
            }
            // Staggered wells and separated gaps cannot share an arbitrary
            // tetromino. Count isolated runs, not just empty area.
            int space = row ^ full;
            int runs = __builtin_popcount(space & ~(space << 1));
            int cells = __builtin_popcount(space);
            int pieces = std::max(runs, (cells + 3) / 4);
            due[when] += cells;
            if (when < H) fragments += std::max(0, 4 * pieces - cells);
            gaps |= full ^ row;
            int narrow = ((row << 1) | 1) & ((row >> 1) | 512) & ~row;
            wells += __builtin_popcount(narrow & last & shaft);
            shaft = last;
            last = narrow;
            jagged += __builtin_popcount((row ^ (row >> 1)) & 511);
        }
        int required = 0, debt = 0;
        for (int k = 0; k < s.cheese; ++k) {
            required += due[k];
            debt = std::max(debt, required - 3 * k);
        }
        // As the goal approaches, harmless leftover material is cheap.
        float runway = std::min(1.f, (s.cheese + unseen) / 7.f);
        int height = base - s.top;
        // The unplayed piece is still available after the preview runs
        // out. I can service deep shafts; O cannot dig a single-cell hole.
        float option = s.hold == empty ? 0.f : reserve[s.hold];
        return weights[9] * packing(s) + weights[0] * s.cheese + weights[1] * debt + weights[2] * buried
             + weights[3] * height * runway + weights[4] * jagged * runway
             + weights[5] * wells + weights[6] * fragments - weights[10] * option
             + weights[7] * std::max(0, height + s.cheese + s.raised - 16);
    }

    bool lock(const State &parent, const Shape &shape, int x, int y, State &s) const {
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
        if (refill || !cleared) s.raised = std::min(unseen, stack - s.cheese);
        return s.top >= s.raised;
    }

    void place(const State &parent, const Shape &shape, int x, int y,
               int cursor, int hold, int root) {
        State s;
        if (!lock(parent, shape, x, y, s)) return;
        s.hold = hold;
        s.cursor = cursor;
        s.root = root;
        if (!s.cheese && !unseen) {
            if (parent.cursor == 0) root_costs[root] = 0;
            if (win < 0) win = root;
            return;
        }
        if (cursor < count) {
            const Piece &next = rules.pieces[queue[cursor]];
            if (!fits(s, next.shape[0], next.spawn, rules.spawn_y + s.raised)) return;
        }
        float value = evaluate(s);
        if (parent.cursor == 0) root_costs[root] = value;
        s.cost = value + weights[8] * parent.history;
        s.history = value + 0.5f * parent.history;
        if (s.cost > cutoff) return;
        candidates.push_back(s);
        // Bound memory and avoid copying/sorting the whole next ply.
        // No discarded position can re-enter the top 2*width.
        if (candidates.size() == size_t(4 * width)) {
            auto middle = candidates.begin() + 2 * width;
            std::nth_element(candidates.begin(), middle, candidates.end(), order);
            cutoff = middle->cost;
            candidates.resize(2 * width);
        }
    }

    void expand(const State &s, bool swap, const Columns &cols) {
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
                  place(s, shape, x, y, idx, held, s.root);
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

    int expected(int draws, int n_moves, int fallback) const {
        // After the next reveal we can change all but the first move.
        // Minimize per draw within each root, then average across draws.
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
                Drop fresh = p == known ? visible : best_drop(s, p, cols);
                Branch after_draw;
                float value = fresh.wins ? -1.f :
                    continuation(visible, fresh, known, p, draws, after_reserve,
                                 p == known ? after_reserve : after_draw, .82f);
                auto &loss = losses[s.root][p];
                loss = std::min(loss, value + .12f * s.cost);
                total += loss;
            }
            if (total < best) {
                best = total;
                fallback = s.root;
            }
        }
        return fallback;
    }

    int run(State &start, const int8_t *moves, int n_moves, int draws) {
        prepare(start);
        for (int m = 0; m < n_moves; ++m, moves += 4) {
            int swap = moves[0], r = moves[1], x = moves[2], y = moves[3];
            root_costs[m] = 1000.f; // immediate top-out unless place succeeds
            int p = swap ? (start.hold == empty ? queue[1] : start.hold) : queue[0];
            place(start, rules.pieces[p].shape[r], x, y, 1 + (swap && start.hold == empty),
                  swap ? queue[0] : start.hold, m);
        }
        const int horizon = std::max(1, count - (start.hold == empty && hold_enabled));
        auto better = [](const State &a, const State &b) { return a.cost < b.cost; };
        int best = -1;
        for (int depth = 1; ; ++depth) {
            if (win >= 0) return win; // first winning ply minimizes pieces
            if (candidates.empty()) return best;
            best = std::min_element(candidates.begin(), candidates.end(), better)->root;
            if (depth == horizon && !hold_enabled) return best;
            // Keep the best history for each transposition, including hold.
            size_t limit = std::min(candidates.size(), size_t(width) * 2);
            if (limit < candidates.size())
                std::nth_element(candidates.begin(), candidates.begin() + limit, candidates.end(), order);
            std::sort(candidates.begin(), candidates.begin() + limit, order);
            beam.clear();
            std::vector<int> slots(4 * width, -1);
            for (size_t i = 0; i < limit && int(beam.size()) < width; ++i) {
                const State &s = candidates[i];
                uint32_t h = (s.hold + 1) * 31 + s.cursor;
                for (int j = s.top; j < H - s.cheese; ++j) h = h * 16777619u ^ s.board[j];
                size_t pos = h % slots.size();
                while (slots[pos] >= 0) {
                    const auto &b = beam[slots[pos]];
                    if (s.hold == b.hold && s.cursor == b.cursor && s.cheese == b.cheese &&
                        s.raised == b.raised && s.board == b.board) break;
                    pos = (pos + 1) % slots.size();
                }
                if (slots[pos] < 0) {
                    slots[pos] = int(beam.size());
                    beam.push_back(s);
                }
            }
            // No descendant can change the action once all roots agree.
            if (std::all_of(beam.begin(), beam.end(), [best](const State &s) { return s.root == best; }))
                return best;
            candidates.clear();
            cutoff = std::numeric_limits<float>::infinity();
            if (depth == horizon) return expected(draws, n_moves, best);
            for (const auto &s : beam) {
                Columns cols(s);
                expand(s, false, cols);
                expand(s, true, cols);
                if (win >= 0) return win;
            }
        }
    }
};
} // namespace

extern "C" int bore_decide_move(const int8_t *rules, const Row *rows, const int8_t *queue,
                                int count, int hold, int hold_enabled, int cheese, int remaining,
                                int stack, int refill, const int8_t *moves, int n_moves,
                                int width, const float *weights, float *root_costs,
                                int draws, int always_change_hole) {
    try {
        Search search{Rules(rules), queue, count, remaining - cheese, stack, width,
                      bool(refill), bool(hold_enabled), {}, weights, {}, {}, -1, root_costs};
        // At 100% messiness, exclude the bottom visible hole. If the
        // stack is empty there is no public anchor. Keep the distribution
        // fixed even when a simulated move clears the last visible row.
        if (always_change_hole && remaining > cheese) search.refill_holes = cheese ? rows[H - 1] : full;
        State start{};
        std::copy_n(rows, H, start.board.begin());
        while (start.top < H && !rows[start.top]) ++start.top;
        start.hold = hold;
        start.cheese = cheese;
        return search.run(start, moves, n_moves, draws);
    } catch (const std::bad_alloc &) {
        return -2;
    }
}
