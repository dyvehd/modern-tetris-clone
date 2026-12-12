// A rollout only needs the material above the garbage. At full messiness
// a single piece can reach at most the first garbage cell. Store the six
// lowest player rows in a word, with bit zero at bottom left.
// Taller plans are pruned, never truncated. The public search and the
// finish still use the full board and exact movement generator.
namespace fastdig {
using Mask = uint64_t;
constexpr Mask area = (Mask(1) << 60) - 1, files = area / full;
inline int pop(Mask x) {
    return __builtin_popcountll(x);
}

struct Orientation {
    int cells[4];
    Mask block, valid;
    int ceiling, bottom;
};
struct ShapeTable {
    Orientation poses[7][4];
    explicit ShapeTable(const Rules &rules) {
        for (int p = 0; p < 7; p++)
            for (int r = 0; r < rules.pieces[p].orientations; r++) {
                auto &s = rules.pieces[p].shape[r];
                auto &o = poses[p][r];
                o.block = 0;
                for (int i = 0; i < 4; i++) {
                    auto [x, y] = s.cells[i];
                    o.cells[i] = x - s.left + 10 * (s.bottom - y);
                    o.block |= Mask(1) << o.cells[i];
                }
                o.valid = files * (full >> (s.right - s.left));
                o.ceiling = 10 * (6 - (s.bottom - s.top));
                int foot = o.block & full;
                o.bottom = (foot & (foot - 1)) ? -1 : __builtin_ctz(foot);
            }
    }
};
struct Node {
    Mask field;
    int depth, hold; // depth includes hypothetical garbage below the field
    float score, history;
    int hidden;      // bottom rows not yet made accessible by a refill
    unsigned roots;  // first/second move pairs reaching this position
};

struct RowInfo {
    int narrow;
    float first, next, top;
};
struct RowTable {
    RowInfo info[1024];
    RowTable() {
        for (int r = 0; r <= full; r++) {
            int narrow = ((r << 1) | 1) & ((r >> 1) | 512) & ~r;
            int adj = pop((r ^ (r >> 1)) & 511), edges = pop(r & 513), n = pop(r), w = pop(narrow);
            info[r] = {narrow, .22f * adj + .29f * w - .19f * edges - .06f * n,
                       .19f * adj + .34f * w - .12f * edges,
                       .20f * adj + .29f * w - .07f * edges + .06f * n};
        }
    }
};
inline const RowTable table;

struct Beam {
    const Rules &rules;
    ShapeTable shapes;
    int holes[H + 1]{};
    int width;
    bool terminal = false;
    unsigned wins = 0;
    std::vector<Node> front, work;
    std::vector<int> seen;
    float cutoff;
    explicit Beam(const Rules &r, int w) : rules(r), shapes(r), width(w), seen(4 * w) {
        front.reserve(w);
        work.reserve(4 * w);
    }
    void prepare(const State &world) {
        for (int i = 1; i <= world.cheese; i++) holes[i] = full ^ world.board[H - i];
    }
    static Mask pack(const State &s) {
        Mask m = 0;
        for (int i = s.top; i < H - s.cheese; i++) m = (m << 10) | s.board[i];
        return m;
    }
    void seed(const State &s, int extra, int reserve, unsigned roots) {
        if (H - s.cheese - s.top <= 6)
            front.push_back({pack(s), s.cheese + extra, reserve, 0, 0, extra - s.raised, roots});
    }

    // A blocker above the nearest dig costs more if its row has many
    // vacancies. An I in hand makes narrow wells much cheaper to resolve.
    float value(Mask m, int depth, int hold) const {
        constexpr float reserve[] = {-.16f, -.27f, -.28f, .44f, .27f, -.30f, .27f};
        const int a = holes[depth], b = depth > 1 ? holes[depth - 1] : 0,
                  c = depth > 2 ? holes[depth - 2] : 0;
        int low = m & full, mid = (m >> 10) & full;
        const auto &u = table.info[low], &v = table.info[mid];
        float x = depth * 1.88f + reserve[hold] + u.first + v.next;
        int high = 0;
        for (Mask q = m >> 20; q; q >>= 10) {
            int r = q & full;
            high |= r;
            x += table.info[r].top;
        }
        Mask covered = (m >> 10) & ~m;
        Mask wells = ((m << 1) | files) & ((m >> 1) | (files << 9)) & ~m;
        int pair = u.narrow & v.narrow;
        x += .35f * pop(covered) + .37f * pop(covered & wells) + .36f * bool(covered) +
             .14f * pop(low | mid | high) + .54f * pop(wells & (wells >> 10) & (wells >> 20));
        if (terminal && depth < 6) {
            // Don't pay to tidy a stack we can leave behind. The last
            // dig needs access to the hole, not a level skyline.
            float anchor = depth * 1.88f + reserve[hold];
            x = anchor + (x - anchor) * (.04f + .16f * depth);
            x += .45f * bool(high & a) + .30f * bool(mid & a) + .20f * bool(high & b);
            if (hold == 0) x -= .22f;
        }
        x += (low & a ? 2.25f - .09f * pop(low) : 0) + (mid & a ? .77f - .08f * pop(mid) : 0) +
             .28f * bool(high & a) + (low & b ? 1.63f - .16f * pop(low) : 0) +
             (mid & b ? .49f - .08f * pop(mid) : 0) + .20f * bool(low & c) + .28f * bool(a == c) +
             .19f * bool(b & ((a << 1) | (a >> 1))) + .54f * bool(pair & a);
        if (hold == 0) x -= .47f * bool(pair) + .73f * bool(pair & a) + .31f * bool(u.narrow & a);
        return x;
    }
    static bool less(const Node &x, const Node &y) { return x.score < y.score; }
    void place(const Node &s, Mask placed, int depth, int hold) {
        if (terminal && !depth) {
            wins |= s.roots;
            return;
        }
        Mask m = s.field | placed;
        Mask check = placed;
        // Skip the row loop unless some row has its leftmost four cells filled.
        if ((m & (m >> 1) & (m >> 2) & (m >> 3)) & files) {
            for (int k = 0; check; k += 10, check >>= 10)
                if (((m >> k) & full) == full) {
                    Mask lo = (Mask(1) << k) - 1;
                    m = (m & lo) | ((m >> 10) & ~lo);
                    k -= 10;
                }
        }
        float v = value(m, depth, hold);
        float cost = v + .16f * s.history;
        if (cost > cutoff) return;
        bool cleared = depth < s.depth || m != (s.field | placed);
        int hidden = std::max(0, depth - (cleared ? combo_floor : 9));
        if (cleared) hidden = std::min(hidden, s.hidden);
        work.push_back({m, depth, hold, cost, v + .5f * s.history, hidden, s.roots});
        if (int(work.size()) == 4 * width) {
            auto mid = work.begin() + 2 * width;
            std::nth_element(work.begin(), mid, work.end(), less);
            cutoff = mid->score;
            work.resize(2 * width);
        }
    }

    void tucks(const Node &s, int piece, int hold) {
        State pos{};
        pos.cheese = 1;
        pos.board[H - 1] = s.depth > s.hidden ? full ^ holes[s.depth] : full;
        pos.top = H - 1;
        for (Mask q = s.field; q; q >>= 10) pos.board[--pos.top] = q & full;
        rests(pos, rules.pieces[piece], rules.spawn_y, Columns(pos), [&](const Shape &shape, int x, int y) {
            int bottom = H - 2 - y - shape.bottom;
            int top = H - 2 - y - shape.top;
            if (top >= 6) return;
            Mask blocks = 0;
            for (int r = shape.top; r <= shape.bottom && y + r < H - 1; r++)
                blocks |= Mask(shape.masks[x + 2][r]) << (10 * (H - 2 - y - r));
            place(s, blocks, s.depth - (bottom < 0), hold);
        });
    }

    void expand(const Node &s, int piece, int hold) {
        Mask drops[4], digs[4]{};
        int count = rules.pieces[piece].orientations;
        for (int i = 0; i < count; i++) {
            const auto &o = shapes.poses[piece][i];
            // A set bit in bad forbids that bottom-left origin. Legal
            // rests are free origins with no free origin one row lower.
            Mask bad = 0;
            for (int offset : o.cells) bad |= s.field >> offset;
            Mask free = o.valid & ~bad;
            Mask land = free & ~(free << 10);
            if (o.bottom >= 0 && s.depth > s.hidden) {
                int x = holes[s.depth] >> o.bottom;
                if ((x & o.valid) && !(s.field & ((o.block << __builtin_ctz(x)) >> 10))) {
                    digs[i] = x;
                    land &= ~Mask(x);
                }
            }
            // A roof over a landing means drop-only enumeration may miss
            // tucks or include unreachable cavities. Use the SRS walk.
            bad |= bad >> 10;
            bad |= bad >> 20;
            bad |= bad >> 40;
            if ((land & bad) || (digs[i] & bad)) {
                tucks(s, piece, hold);
                return;
            }
            drops[i] = land & ((Mask(1) << o.ceiling) - 1);
        }
        for (int i = 0; i < count; i++) {
            Mask shape = shapes.poses[piece][i].block;
            if (digs[i]) place(s, (shape << __builtin_ctzll(digs[i])) >> 10, s.depth - 1, hold);
            for (Mask q = drops[i]; q; q &= q - 1) place(s, shape << __builtin_ctzll(q), s.depth, hold);
        }
    }

    void advance(int piece) {
        wins = 0;
        cutoff = std::numeric_limits<float>::infinity();
        for (const auto &s : front) {
            expand(s, piece, s.hold);
            if (piece != s.hold) expand(s, s.hold, piece);
        }
        int k = std::min<int>(work.size(), 2 * width);
        if (k < int(work.size())) std::nth_element(work.begin(), work.begin() + k, work.end(), less);
        std::sort(work.begin(), work.begin() + k, less);
        front.clear();
        std::fill(seen.begin(), seen.end(), -1);
        for (int i = 0; i < k && int(front.size()) < width; i++) {
            auto &s = work[i];
            size_t h = ((s.field + s.hold * 13) * 0x9e3779b97f4a7c15ULL >> 32) % seen.size();
            while (seen[h] >= 0) {
                const auto &b = front[seen[h]];
                if (s.field == b.field && s.hold == b.hold && s.depth == b.depth && s.hidden == b.hidden)
                    break;
                h = (h + 1) % seen.size();
            }
            if (seen[h] < 0) {
                seen[h] = front.size();
                front.push_back(s);
            } else {
                front[seen[h]].roots |= s.roots;
            }
        }
        work.clear();
    }
};
} // namespace fastdig
