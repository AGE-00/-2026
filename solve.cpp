/*
 * MIT License
 *
 * Copyright (c) 2026 omoch1
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>

#include "io_struct.hpp"

using io_struct::input_t;
using io_struct::output_t;

namespace
{

constexpr int PARAMS = 128;
constexpr int MAX_V = 64;

int N = 0;
uint64_t g_adj[MAX_V];
uint64_t g_non_adj[MAX_V];
long long g_w[MAX_V];
std::array<std::array<int32_t, PARAMS>, MAX_V> g_v{};
std::array<int32_t, PARAMS> g_req{};
int g_degree[MAX_V];
int g_order_by_weight[MAX_V];
int g_order_by_degree[MAX_V];
int g_order_count = 0;

long long g_best_T = -1;
uint64_t g_best_clique = 0;

inline int pop_lsb(uint64_t &mask)
{
    const int v = __builtin_ctzll(mask);
    mask &= (mask - 1);
    return v;
}

inline bool has_bit(uint64_t mask, int v)
{
    return ((mask >> v) & 1ULL) != 0ULL;
}

inline void update_best(long long T, uint64_t clique)
{
    if (T > g_best_T)
    {
        g_best_T = T;
        g_best_clique = clique;
    }
}

inline void remove_vertex(int32_t *psum, int &deficit, int v)
{
    for (int k = 0; k < PARAMS; ++k)
    {
        const bool before = (psum[k] < g_req[k]);
        psum[k] -= g_v[v][k];
        const bool after = (psum[k] < g_req[k]);
        if (!before && after)
        {
            ++deficit;
        }
    }
}

inline void restore_vertex(int32_t *psum, int &deficit, int v)
{
    for (int k = 0; k < PARAMS; ++k)
    {
        const bool before = (psum[k] < g_req[k]);
        psum[k] += g_v[v][k];
        const bool after = (psum[k] < g_req[k]);
        if (before && !after)
        {
            --deficit;
        }
    }
}

long long weighted_coloring_upper_bound(uint64_t active)
{
    if (active == 0ULL)
    {
        return 0;
    }

    uint64_t color_set[MAX_V];
    long long color_max[MAX_V];
    int color_count = 0;
    long long class_max_sum = 0;

    for (int i = 0; i < g_order_count; ++i)
    {
        const int v = g_order_by_degree[i];
        if (!has_bit(active, v))
        {
            continue;
        }

        bool placed = false;
        for (int c = 0; c < color_count; ++c)
        {
            if ((color_set[c] & g_adj[v]) == 0ULL)
            {
                color_set[c] |= (1ULL << v);
                if (g_w[v] > color_max[c])
                {
                    class_max_sum += (g_w[v] - color_max[c]);
                    color_max[c] = g_w[v];
                }
                placed = true;
                break;
            }
        }

        if (!placed)
        {
            color_set[color_count] = (1ULL << v);
            color_max[color_count] = g_w[v];
            class_max_sum += g_w[v];
            ++color_count;
        }
    }

    long long top_sum = 0;
    int used = 0;
    for (int i = 0; i < g_order_count && used < color_count; ++i)
    {
        const int v = g_order_by_weight[i];
        if (!has_bit(active, v))
        {
            continue;
        }
        top_sum += g_w[v];
        ++used;
    }

    return std::min(class_max_sum, top_sum);
}

bool pick_branch_vertex(uint64_t active, int &best_u, uint64_t &best_Z, long long &best_wZ)
{
    best_u = -1;
    best_Z = 0ULL;
    best_wZ = 0;
    long long best_score = -1;

    uint64_t t = active;
    while (t)
    {
        const int u = pop_lsb(t);
        const uint64_t Z = active & g_non_adj[u];
        if (Z == 0ULL)
        {
            continue;
        }

        long long wZ = 0;
        uint64_t zt = Z;
        while (zt)
        {
            const int z = pop_lsb(zt);
            wZ += g_w[z];
        }

        const long long score = g_w[u] * wZ;
        if (score > best_score)
        {
            best_score = score;
            best_u = u;
            best_Z = Z;
            best_wZ = wZ;
        }
    }

    return best_u != -1;
}

void branch_search(uint64_t active, long long active_weight, int32_t *psum, int deficit)
{
    if (active_weight <= g_best_T)
    {
        return;
    }
    if (deficit > 0)
    {
        return;
    }

    const long long ub = weighted_coloring_upper_bound(active);
    if (ub <= g_best_T)
    {
        return;
    }

    int u;
    uint64_t Z;
    long long wZ;
    if (!pick_branch_vertex(active, u, Z, wZ))
    {
        update_best(active_weight, active);
        return;
    }

    const uint64_t bit_u = (1ULL << u);

    auto branch_exclude_u = [&]()
    {
        remove_vertex(psum, deficit, u);
        branch_search(active & ~bit_u, active_weight - g_w[u], psum, deficit);
        restore_vertex(psum, deficit, u);
    };

    auto branch_include_u = [&]()
    {
        uint64_t removed = Z;
        uint64_t t = removed;
        while (t)
        {
            const int v = pop_lsb(t);
            remove_vertex(psum, deficit, v);
        }

        branch_search(active & ~removed, active_weight - wZ, psum, deficit);

        t = removed;
        while (t)
        {
            const int v = pop_lsb(t);
            restore_vertex(psum, deficit, v);
        }
    };

    if (g_w[u] <= wZ)
    {
        branch_exclude_u();
        branch_include_u();
    }
    else
    {
        branch_include_u();
        branch_exclude_u();
    }
}

long long evaluate_feasible_weight(uint64_t clique)
{
    if (clique == 0ULL)
    {
        return -1;
    }

    int32_t psum[PARAMS] = {};
    long long total = 0;

    uint64_t t = clique;
    while (t)
    {
        const int v = pop_lsb(t);
        total += g_w[v];
        for (int k = 0; k < PARAMS; ++k)
        {
            psum[k] += g_v[v][k];
        }
    }

    for (int k = 0; k < PARAMS; ++k)
    {
        if (psum[k] < g_req[k])
        {
            return -1;
        }
    }

    return total;
}

uint64_t greedy_feasible_clique(uint64_t all, int mode)
{
    uint64_t clique = 0ULL;
    uint64_t cand = all;
    int32_t psum[PARAMS] = {};

    for (;;)
    {
        bool feasible = true;
        for (int k = 0; k < PARAMS; ++k)
        {
            if (psum[k] < g_req[k])
            {
                feasible = false;
                break;
            }
        }
        if (feasible)
        {
            break;
        }

        int best_v = -1;
        long long best_score = std::numeric_limits<long long>::min();
        uint64_t t = cand;
        while (t)
        {
            const int v = pop_lsb(t);
            long long cover = 0;
            for (int k = 0; k < PARAMS; ++k)
            {
                const int need = g_req[k] - psum[k];
                if (need > 0)
                {
                    cover += std::min(need, static_cast<int>(g_v[v][k]));
                }
            }

            long long score;
            if (mode == 0)
            {
                score = cover * 1000000LL + g_w[v];
            }
            else if (mode == 1)
            {
                score = g_w[v] * 1000000LL + cover;
            }
            else
            {
                score = cover * 100LL + g_w[v];
            }

            if (score > best_score)
            {
                best_score = score;
                best_v = v;
            }
        }

        if (best_v < 0)
        {
            return 0ULL;
        }

        clique |= (1ULL << best_v);
        for (int k = 0; k < PARAMS; ++k)
        {
            psum[k] += g_v[best_v][k];
        }
        cand &= g_adj[best_v];
    }

    while (cand)
    {
        int best_v = -1;
        long long best_w = -1;
        uint64_t t = cand;
        while (t)
        {
            const int v = pop_lsb(t);
            if (g_w[v] > best_w)
            {
                best_w = g_w[v];
                best_v = v;
            }
        }
        if (best_v < 0)
        {
            break;
        }

        clique |= (1ULL << best_v);
        cand &= g_adj[best_v];
    }

    return clique;
}

void build_orders(uint64_t all)
{
    g_order_count = 0;
    uint64_t t = all;
    while (t)
    {
        const int v = pop_lsb(t);
        g_order_by_weight[g_order_count] = v;
        g_order_by_degree[g_order_count] = v;
        ++g_order_count;
    }

    std::sort(g_order_by_weight, g_order_by_weight + g_order_count,
              [](int a, int b)
              {
                  if (g_w[a] != g_w[b])
                  {
                      return g_w[a] > g_w[b];
                  }
                  if (g_degree[a] != g_degree[b])
                  {
                      return g_degree[a] > g_degree[b];
                  }
                  return a < b;
              });

    std::sort(g_order_by_degree, g_order_by_degree + g_order_count,
              [](int a, int b)
              {
                  if (g_degree[a] != g_degree[b])
                  {
                      return g_degree[a] > g_degree[b];
                  }
                  if (g_w[a] != g_w[b])
                  {
                      return g_w[a] > g_w[b];
                  }
                  return a < b;
              });
}

} // namespace

void solve(input_t &input, output_t &output)
{
    N = input.N;
    if (N <= 0 || N > MAX_V)
    {
        return;
    }

    for (int i = 0; i < N; ++i)
    {
        uint64_t mask = 0ULL;
        long long ww = 0;
        for (int j = 0; j < N; ++j)
        {
            if (i != j && input.A[i][j])
            {
                mask |= (1ULL << j);
            }
        }
        g_adj[i] = mask;

        for (int k = 0; k < PARAMS; ++k)
        {
            g_v[i][k] = input.v[i][k];
            ww += g_v[i][k];
        }
        g_w[i] = ww;
    }
    for (int k = 0; k < PARAMS; ++k)
    {
        g_req[k] = input.r[k];
    }

    const uint64_t all = (N == 64) ? ~0ULL : ((1ULL << N) - 1ULL);

    for (int i = 0; i < N; ++i)
    {
        g_non_adj[i] = (~g_adj[i]) & all & ~(1ULL << i);
        g_degree[i] = __builtin_popcountll(g_adj[i] & all);
    }

    build_orders(all);

    g_best_T = -1;
    g_best_clique = 0ULL;

    for (int mode = 0; mode < 3; ++mode)
    {
        const uint64_t gc = greedy_feasible_clique(all, mode);
        const long long gt = evaluate_feasible_weight(gc);
        if (gt > g_best_T)
        {
            g_best_T = gt;
            g_best_clique = gc;
        }
    }

    int32_t root_psum[PARAMS] = {};
    long long root_weight = 0;
    uint64_t t = all;
    while (t)
    {
        const int v = pop_lsb(t);
        root_weight += g_w[v];
        for (int k = 0; k < PARAMS; ++k)
        {
            root_psum[k] += g_v[v][k];
        }
    }

    int root_deficit = 0;
    for (int k = 0; k < PARAMS; ++k)
    {
        if (root_psum[k] < g_req[k])
        {
            ++root_deficit;
        }
    }

    branch_search(all, root_weight, root_psum, root_deficit);

    if (g_best_clique == 0ULL)
    {
        return;
    }

    int members[MAX_V];
    int mcount = 0;
    t = g_best_clique;
    while (t)
    {
        const int v = pop_lsb(t);
        members[mcount++] = v + 1; // 1-indexed
    }
    std::sort(members, members + mcount);

    output.K_size = mcount;
    output.T = g_best_T;
    for (int i = 0; i < mcount; ++i)
    {
        output.members[i] = members[i];
    }
}
