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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define USE_AVX512_KERNEL 1
#define USE_AVX2_KERNEL 0
#elif defined(__AVX2__)
#include <immintrin.h>
#define USE_AVX512_KERNEL 0
#define USE_AVX2_KERNEL 1
#else
#define USE_AVX512_KERNEL 0
#define USE_AVX2_KERNEL 0
#endif

#include "io_struct.hpp"

using io_struct::input_t;
using io_struct::output_t;

namespace
{

constexpr int P = 128;
constexpr int MAX_N = 64;
constexpr int COLORING_BOUND_VERTEX_THRESHOLD = 16;
constexpr int TASK_DEPTH_LIMIT = 5;
constexpr int TASK_VERTEX_THRESHOLD = 12;
constexpr int DENSE_N64_EDGE_DENSITY_PERCENT = 93;
constexpr std::chrono::milliseconds TIME_LIMIT_MS(2700);

int N;
alignas(64) uint64_t adj[MAX_N];
alignas(64) uint64_t nadj[MAX_N];
alignas(64) long long w[MAX_N];
alignas(64) int32_t vp[MAX_N][P];
alignas(64) int32_t req[P];
int sorted_by_weight[MAX_N];
int sorted_by_degree_arr[MAX_N];
int degree[MAX_N];
int sorted_count;

std::atomic<long long> g_best_T;
uint64_t g_best_clique;
std::atomic<bool> g_timeout;
std::chrono::steady_clock::time_point g_deadline;

inline int pop_lsb(uint64_t &x)
{
    const int v = __builtin_ctzll(x);
    x &= (x - 1);
    return v;
}

inline int popcount_u64(uint64_t x)
{
    return __builtin_popcountll(x);
}

inline bool has_bit(uint64_t mask, int v)
{
    return ((mask >> v) & 1ULL) != 0ULL;
}

inline bool is_timeout_fast()
{
    return std::chrono::steady_clock::now() >= g_deadline;
}

inline void update_global_best(long long T, uint64_t clique)
{
    if (T <= g_best_T.load(std::memory_order_relaxed))
    {
        return;
    }
    #pragma omp critical(best_update)
    {
        if (T > g_best_T.load(std::memory_order_relaxed))
        {
            g_best_T.store(T, std::memory_order_relaxed);
            g_best_clique = clique;
        }
    }
}

inline long long weighted_coloring_bound(uint64_t active)
{
    int nc = 0;
    uint64_t classes[MAX_N];
    long long color_max[MAX_N];
    long long class_max_sum = 0;

    for (int i = 0; i < sorted_count; ++i)
    {
        const int v = sorted_by_degree_arr[i];
        if (!has_bit(active, v))
        {
            continue;
        }

        const uint64_t av = adj[v];
        int c = 0;
        for (; c < nc; ++c)
        {
            if ((classes[c] & av) == 0ULL)
            {
                classes[c] |= (1ULL << v);
                if (w[v] > color_max[c])
                {
                    class_max_sum += (w[v] - color_max[c]);
                    color_max[c] = w[v];
                }
                break;
            }
        }
        if (c == nc)
        {
            classes[nc] = (1ULL << v);
            color_max[nc] = w[v];
            class_max_sum += w[v];
            ++nc;
        }
    }

    // Dual bound: top-k weights where k = number of color classes
    long long top_sum = 0;
    int used = 0;
    for (int i = 0; i < sorted_count && used < nc; ++i)
    {
        const int v = sorted_by_weight[i];
        if (!has_bit(active, v))
        {
            continue;
        }
        top_sum += w[v];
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

    uint64_t tmp = active;
    while (tmp)
    {
        const int u = pop_lsb(tmp);
        const uint64_t Z = active & nadj[u];
        if (Z == 0ULL)
        {
            continue;
        }

        long long wZ = 0;
        uint64_t zt = Z;
        while (zt)
        {
            wZ += w[pop_lsb(zt)];
        }

        const long long score = w[u] * wZ;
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

inline void apply_removal_inplace_fwd(int32_t *psum, int &deficit, int removed)
{
#if USE_AVX512_KERNEL
    int delta = 0;
    const int32_t *vr = vp[removed];
    for (int k = 0; k < P; k += 16)
    {
        const __m512i ps = _mm512_load_si512(reinterpret_cast<const __m512i *>(psum + k));
        const __m512i vv = _mm512_load_si512(reinterpret_cast<const __m512i *>(vr + k));
        const __m512i rr = _mm512_load_si512(reinterpret_cast<const __m512i *>(req + k));
        const __m512i np = _mm512_sub_epi32(ps, vv);
        const __mmask16 sat_before = _mm512_cmp_epi32_mask(ps, rr, _MM_CMPINT_GE);
        const __mmask16 sat_after = _mm512_cmp_epi32_mask(np, rr, _MM_CMPINT_GE);
        delta += __builtin_popcount(static_cast<unsigned int>(sat_before & ~sat_after));
        _mm512_store_si512(reinterpret_cast<__m512i *>(psum + k), np);
    }
    deficit += delta;
#elif USE_AVX2_KERNEL
    int delta = 0;
    const int32_t *vr = vp[removed];
    const __m256i one = _mm256_set1_epi32(1);
    for (int k = 0; k < P; k += 8)
    {
        const __m256i ps = _mm256_load_si256(reinterpret_cast<const __m256i *>(psum + k));
        const __m256i vv = _mm256_load_si256(reinterpret_cast<const __m256i *>(vr + k));
        const __m256i rr = _mm256_load_si256(reinterpret_cast<const __m256i *>(req + k));
        const __m256i rr_minus_one = _mm256_sub_epi32(rr, one);
        const __m256i np = _mm256_sub_epi32(ps, vv);
        const __m256i sat_before = _mm256_cmpgt_epi32(ps, rr_minus_one);
        const __m256i sat_after = _mm256_cmpgt_epi32(np, rr_minus_one);
        const unsigned int before_mask = static_cast<unsigned int>(
            _mm256_movemask_ps(_mm256_castsi256_ps(sat_before)));
        const unsigned int after_mask = static_cast<unsigned int>(
            _mm256_movemask_ps(_mm256_castsi256_ps(sat_after)));
        delta += __builtin_popcount(before_mask & ~after_mask);
        _mm256_store_si256(reinterpret_cast<__m256i *>(psum + k), np);
    }
    deficit += delta;
#else
    int delta = 0;
    const int32_t *vr = vp[removed];
    for (int k = 0; k < P; ++k)
    {
        const bool before = (psum[k] >= req[k]);
        psum[k] -= vr[k];
        const bool after = (psum[k] >= req[k]);
        if (before && !after)
        {
            ++delta;
        }
    }
    deficit += delta;
#endif
}

inline void apply_removal_inplace_bwd(int32_t *psum, int &deficit, int removed)
{
#if USE_AVX512_KERNEL
    int delta = 0;
    const int32_t *vr = vp[removed];
    for (int k = 0; k < P; k += 16)
    {
        const __m512i ps = _mm512_load_si512(reinterpret_cast<const __m512i *>(psum + k));
        const __m512i vv = _mm512_load_si512(reinterpret_cast<const __m512i *>(vr + k));
        const __m512i rr = _mm512_load_si512(reinterpret_cast<const __m512i *>(req + k));
        const __m512i np = _mm512_add_epi32(ps, vv);
        const __mmask16 sat_before = _mm512_cmp_epi32_mask(ps, rr, _MM_CMPINT_GE);
        const __mmask16 sat_after = _mm512_cmp_epi32_mask(np, rr, _MM_CMPINT_GE);
        delta += __builtin_popcount(static_cast<unsigned int>((~sat_before) & sat_after));
        _mm512_store_si512(reinterpret_cast<__m512i *>(psum + k), np);
    }
    deficit -= delta;
#elif USE_AVX2_KERNEL
    int delta = 0;
    const int32_t *vr = vp[removed];
    const __m256i one = _mm256_set1_epi32(1);
    for (int k = 0; k < P; k += 8)
    {
        const __m256i ps = _mm256_load_si256(reinterpret_cast<const __m256i *>(psum + k));
        const __m256i vv = _mm256_load_si256(reinterpret_cast<const __m256i *>(vr + k));
        const __m256i rr = _mm256_load_si256(reinterpret_cast<const __m256i *>(req + k));
        const __m256i rr_minus_one = _mm256_sub_epi32(rr, one);
        const __m256i np = _mm256_add_epi32(ps, vv);
        const __m256i sat_before = _mm256_cmpgt_epi32(ps, rr_minus_one);
        const __m256i sat_after = _mm256_cmpgt_epi32(np, rr_minus_one);
        const unsigned int before_mask = static_cast<unsigned int>(
            _mm256_movemask_ps(_mm256_castsi256_ps(sat_before)));
        const unsigned int after_mask = static_cast<unsigned int>(
            _mm256_movemask_ps(_mm256_castsi256_ps(sat_after)));
        delta += __builtin_popcount((~before_mask) & after_mask);
        _mm256_store_si256(reinterpret_cast<__m256i *>(psum + k), np);
    }
    deficit -= delta;
#else
    int delta = 0;
    const int32_t *vr = vp[removed];
    for (int k = 0; k < P; ++k)
    {
        const bool before = (psum[k] >= req[k]);
        psum[k] += vr[k];
        const bool after = (psum[k] >= req[k]);
        if (!before && after)
        {
            ++delta;
        }
    }
    deficit -= delta;
#endif
}

inline void apply_removal_copy(int32_t *dst, const int32_t *src, int &deficit, int removed)
{
#if USE_AVX512_KERNEL
    int delta = 0;
    const int32_t *vr = vp[removed];
    for (int k = 0; k < P; k += 16)
    {
        const __m512i ps = _mm512_load_si512(reinterpret_cast<const __m512i *>(src + k));
        const __m512i vv = _mm512_load_si512(reinterpret_cast<const __m512i *>(vr + k));
        const __m512i rr = _mm512_load_si512(reinterpret_cast<const __m512i *>(req + k));
        const __m512i np = _mm512_sub_epi32(ps, vv);
        const __mmask16 sat_before = _mm512_cmp_epi32_mask(ps, rr, _MM_CMPINT_GE);
        const __mmask16 sat_after = _mm512_cmp_epi32_mask(np, rr, _MM_CMPINT_GE);
        delta += __builtin_popcount(static_cast<unsigned int>(sat_before & ~sat_after));
        _mm512_store_si512(reinterpret_cast<__m512i *>(dst + k), np);
    }
    deficit += delta;
#else
    std::memcpy(dst, src, sizeof(int32_t) * P);
    apply_removal_inplace_fwd(dst, deficit, removed);
#endif
}

void branch_seq(uint64_t active, long long active_weight,
                int32_t *psum, int &deficit,
                long long &local_best_T, uint64_t &local_best_clique)
{
    if (active_weight <= local_best_T)
    {
        return;
    }
    if (__builtin_expect(deficit > 0, 0))
    {
        return;
    }
    if (popcount_u64(active) > COLORING_BOUND_VERTEX_THRESHOLD)
    {
        const long long ub = weighted_coloring_bound(active);
        if (ub <= local_best_T)
        {
            return;
        }
    }

    int u;
    uint64_t Z;
    long long wZ;
    if (!pick_branch_vertex(active, u, Z, wZ))
    {
        local_best_T = active_weight;
        local_best_clique = active;
        return;
    }

    const uint64_t bit_u = (1ULL << u);
    const uint64_t child_exclude_active = active & ~bit_u;
    const long long child_exclude_weight = active_weight - w[u];
    const uint64_t child_include_active = active & ~Z;
    const long long child_include_weight = active_weight - wZ;

    auto branch_exclude_u = [&]()
    {
        if (child_exclude_weight <= local_best_T)
        {
            return;
        }
        apply_removal_inplace_fwd(psum, deficit, u);
        if (deficit == 0)
        {
            branch_seq(child_exclude_active, child_exclude_weight, psum, deficit, local_best_T, local_best_clique);
        }
        apply_removal_inplace_bwd(psum, deficit, u);
    };

    auto branch_include_u = [&]()
    {
        if (child_include_weight <= local_best_T)
        {
            return;
        }
        uint64_t zt = Z;
        while (zt)
        {
            apply_removal_inplace_fwd(psum, deficit, pop_lsb(zt));
        }
        if (deficit == 0)
        {
            branch_seq(child_include_active, child_include_weight, psum, deficit, local_best_T, local_best_clique);
        }
        zt = Z;
        while (zt)
        {
            apply_removal_inplace_bwd(psum, deficit, pop_lsb(zt));
        }
    };

    if (w[u] <= wZ)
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

void branch_par(uint64_t active, long long active_weight,
                const int32_t *psum, int deficit, int depth)
{
    if (g_timeout.load(std::memory_order_relaxed))
    {
        return;
    }
    if ((depth & 31) == 0 && is_timeout_fast())
    {
        g_timeout.store(true, std::memory_order_relaxed);
        return;
    }

    const long long current_best = g_best_T.load(std::memory_order_relaxed);
    if (active_weight <= current_best)
    {
        return;
    }
    if (__builtin_expect(deficit > 0, 0))
    {
        return;
    }
    if (weighted_coloring_bound(active) <= current_best)
    {
        return;
    }

    int u;
    uint64_t Z;
    long long wZ;
    if (!pick_branch_vertex(active, u, Z, wZ))
    {
        update_global_best(active_weight, active);
        return;
    }

    if (depth < TASK_DEPTH_LIMIT && popcount_u64(active) >= TASK_VERTEX_THRESHOLD)
    {
        const uint64_t child_exclude_active = active & ~(1ULL << u);
        const long long child_exclude_weight = active_weight - w[u];
        const uint64_t child_include_active = active & ~Z;
        const long long child_include_weight = active_weight - wZ;

        if (child_exclude_weight > current_best)
        {
            #pragma omp task shared(g_best_T, g_best_clique, g_timeout)
            {
                alignas(64) int32_t ps[P];
                int d = deficit;
                apply_removal_copy(ps, psum, d, u);
                branch_par(child_exclude_active, child_exclude_weight, ps, d, depth + 1);
            }
        }

        if (child_include_weight > current_best)
        {
            #pragma omp task shared(g_best_T, g_best_clique, g_timeout)
            {
                alignas(64) int32_t ps[P];
                int d = deficit;
                uint64_t zt = Z;
                const int first_v = pop_lsb(zt);
                apply_removal_copy(ps, psum, d, first_v);
                while (zt)
                {
                    apply_removal_inplace_fwd(ps, d, pop_lsb(zt));
                }
                branch_par(child_include_active, child_include_weight, ps, d, depth + 1);
            }
        }

        #pragma omp taskwait
    }
    else
    {
        long long lb = current_best;
        uint64_t lc = 0;
        alignas(64) int32_t local_ps[P];
        std::memcpy(local_ps, psum, sizeof(local_ps));
        int local_def = deficit;
        branch_seq(active, active_weight, local_ps, local_def, lb, lc);
    }
}

uint64_t greedy_clique(uint64_t active, int mode)
{
    for (;;)
    {
        int worst = -1;
        long long best = (mode == 1) ? -1 : std::numeric_limits<long long>::max();

        uint64_t tmp = active;
        while (tmp)
        {
            const int v = pop_lsb(tmp);
            const uint64_t conflicts = active & nadj[v] & ~(1ULL << v);
            if (conflicts == 0ULL)
            {
                continue;
            }

            if (mode == 0)
            {
                if (w[v] < best)
                {
                    best = w[v];
                    worst = v;
                }
            }
            else if (mode == 1)
            {
                const long long c = popcount_u64(conflicts);
                if (c > best)
                {
                    best = c;
                    worst = v;
                }
            }
            else
            {
                const long long c = popcount_u64(conflicts) + 1;
                const long long lhs = w[v] * 1000000LL;
                const long long rhs = best * c;
                if (lhs < rhs)
                {
                    best = w[v];
                    worst = v;
                }
            }
        }

        if (worst == -1)
        {
            return active;
        }
        active &= ~(1ULL << worst);
    }
}

inline uint64_t extend_clique(uint64_t clique, uint64_t all)
{
    uint64_t candidates = all & ~clique;
    for (;;)
    {
        int best_v = -1;
        long long best_w = -1;
        uint64_t tmp = candidates;
        while (tmp)
        {
            const int v = pop_lsb(tmp);
            if ((clique & ~adj[v]) == 0ULL && w[v] > best_w)
            {
                best_w = w[v];
                best_v = v;
            }
        }

        if (best_v == -1)
        {
            return clique;
        }
        clique |= (1ULL << best_v);
        candidates &= adj[best_v];
    }
}

long long evaluate_clique(uint64_t clique)
{
    if (clique == 0ULL)
    {
        return -1;
    }

    uint64_t vt = clique;
    while (vt)
    {
        const int v = pop_lsb(vt);
        if (((clique & ~(1ULL << v)) & ~adj[v]) != 0ULL)
        {
            return -1;
        }
    }

#if USE_AVX512_KERNEL
    __m512i sums[8];
    for (int i = 0; i < 8; ++i)
    {
        sums[i] = _mm512_setzero_si512();
    }

    uint64_t t = clique;
    while (t)
    {
        const int v = pop_lsb(t);
        for (int i = 0; i < 8; ++i)
        {
            sums[i] = _mm512_add_epi32(sums[i],
                _mm512_load_si512(reinterpret_cast<const __m512i *>(vp[v] + i * 16)));
        }
    }

    for (int i = 0; i < 8; ++i)
    {
        const __m512i rr = _mm512_load_si512(reinterpret_cast<const __m512i *>(req + i * 16));
        if (_mm512_cmpgt_epi32_mask(rr, sums[i]) != 0)
        {
            return -1;
        }
    }
#else
    alignas(64) int32_t sum[P] = {};

    uint64_t t = clique;
    while (t)
    {
        const int v = pop_lsb(t);
        for (int k = 0; k < P; ++k)
        {
            sum[k] += vp[v][k];
        }
    }

    for (int k = 0; k < P; ++k)
    {
        if (sum[k] < req[k])
        {
            return -1;
        }
    }
#endif

    long long total = 0;
    t = clique;
    while (t)
    {
        total += w[pop_lsb(t)];
    }
    return total;
}

inline long long clique_weight(uint64_t clique)
{
    if (clique == 0ULL)
    {
        return -1;
    }
    long long total = 0;
    while (clique)
    {
        total += w[pop_lsb(clique)];
    }
    return total;
}

uint64_t reduce_dominated_vertices(uint64_t active, bool single_pass)
{
    bool changed = true;
    while (changed)
    {
        changed = false;
        uint64_t uu = active;
        while (uu)
        {
            const int u = pop_lsb(uu);
            if (!has_bit(active, u))
            {
                continue;
            }

            uint64_t vv = active & ~(1ULL << u);
            while (vv)
            {
                const int v = pop_lsb(vv);
                if (w[v] < w[u])
                {
                    continue;
                }

                if (((adj[u] >> v) & 1ULL) != 0ULL)
                {
                    continue;
                }

                const uint64_t nu = active & adj[u];
                const uint64_t nv = active & adj[v];
                if ((nu & ~nv) != 0ULL)
                {
                    continue;
                }

                bool dominated = true;
#if USE_AVX512_KERNEL
                for (int k = 0; k < P; k += 16)
                {
                    const __m512i vu = _mm512_load_si512(reinterpret_cast<const __m512i *>(vp[u] + k));
                    const __m512i vv_val = _mm512_load_si512(reinterpret_cast<const __m512i *>(vp[v] + k));
                    if (_mm512_cmpgt_epi32_mask(vu, vv_val) != 0)
                    {
                        dominated = false;
                        break;
                    }
                }
#else
                for (int k = 0; k < P; ++k)
                {
                    if (vp[v][k] < vp[u][k])
                    {
                        dominated = false;
                        break;
                    }
                }
#endif
                if (!dominated)
                {
                    continue;
                }

                active &= ~(1ULL << u);
                changed = true;
                break;
            }
        }
        if (single_pass)
        {
            break;
        }
    }
    return active;
}

uint64_t greedy_clique_by_degree(uint64_t active)
{
    for (;;)
    {
        int worst = -1;
        int best_deg = std::numeric_limits<int>::max();
        uint64_t tmp = active;
        while (tmp)
        {
            const int v = pop_lsb(tmp);
            if ((active & nadj[v] & ~(1ULL << v)) == 0ULL)
            {
                continue;
            }
            const int d = popcount_u64(active & adj[v]);
            if (d < best_deg)
            {
                best_deg = d;
                worst = v;
            }
        }

        if (worst == -1)
        {
            return active;
        }
        active &= ~(1ULL << worst);
    }
}

uint64_t greedy_requirement_clique(uint64_t all, int mode)
{
    uint64_t clique = 0ULL;
    uint64_t cand = all;
    alignas(64) int32_t psum[P] = {};

    for (;;)
    {
        bool feasible = true;
        for (int k = 0; k < P; ++k)
        {
            if (psum[k] < req[k])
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
            for (int k = 0; k < P; ++k)
            {
                const int32_t need = req[k] - psum[k];
                if (need > 0)
                {
                    cover += std::min(need, vp[v][k]);
                }
            }

            long long score;
            if (mode == 0)
            {
                score = cover * 1000000LL + w[v];
            }
            else if (mode == 1)
            {
                score = w[v] * 1000000LL + cover;
            }
            else
            {
                score = cover * 100LL + w[v];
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
        cand &= adj[best_v];
        for (int k = 0; k < P; ++k)
        {
            psum[k] += vp[best_v][k];
        }
    }

    // Extend with max-weight vertices
    while (cand)
    {
        int best_v = -1;
        long long best_w = -1;
        uint64_t t = cand;
        while (t)
        {
            const int v = pop_lsb(t);
            if (w[v] > best_w)
            {
                best_w = w[v];
                best_v = v;
            }
        }
        if (best_v < 0)
        {
            break;
        }
        clique |= (1ULL << best_v);
        cand &= adj[best_v];
    }

    return clique;
}

uint64_t local_search(uint64_t clique, uint64_t all, long long best_T)
{
    bool improved = true;
    while (improved)
    {
        improved = false;
        uint64_t in = clique;
        while (in)
        {
            const int remove_v = pop_lsb(in);
            const uint64_t reduced = clique & ~(1ULL << remove_v);
            uint64_t addable = all & ~clique;

            uint64_t t = reduced;
            while (t)
            {
                addable &= adj[pop_lsb(t)];
            }

            uint64_t nc = reduced;
            uint64_t ac = addable;
            while (ac)
            {
                int best_v = -1;
                long long best_w = -1;
                uint64_t at = ac;
                while (at)
                {
                    const int v = pop_lsb(at);
                    if ((nc & ~adj[v]) == 0ULL && w[v] > best_w)
                    {
                        best_w = w[v];
                        best_v = v;
                    }
                }

                if (best_v == -1)
                {
                    break;
                }
                nc |= (1ULL << best_v);
                ac &= adj[best_v];
            }

            const long long nt = evaluate_clique(nc);
            if (nt > best_T)
            {
                best_T = nt;
                clique = nc;
                improved = true;
                break;
            }
        }
    }
    return clique;
}

void build_weight_order(uint64_t active)
{
    sorted_count = 0;
    uint64_t t = active;
    while (t)
    {
        const int v = pop_lsb(t);
        degree[v] = popcount_u64(adj[v] & active);
        sorted_by_weight[sorted_count] = v;
        sorted_by_degree_arr[sorted_count] = v;
        ++sorted_count;
    }

    // Sort by weight descending
    for (int i = 1; i < sorted_count; ++i)
    {
        const int key = sorted_by_weight[i];
        const long long kw = w[key];
        int j = i - 1;
        while (j >= 0 && w[sorted_by_weight[j]] < kw)
        {
            sorted_by_weight[j + 1] = sorted_by_weight[j];
            --j;
        }
        sorted_by_weight[j + 1] = key;
    }

    // Sort by degree descending (ties broken by weight descending)
    for (int i = 1; i < sorted_count; ++i)
    {
        const int key = sorted_by_degree_arr[i];
        const int kd = degree[key];
        const long long kw = w[key];
        int j = i - 1;
        while (j >= 0)
        {
            const int oj = sorted_by_degree_arr[j];
            if (degree[oj] > kd || (degree[oj] == kd && w[oj] >= kw))
            {
                break;
            }
            sorted_by_degree_arr[j + 1] = oj;
            --j;
        }
        sorted_by_degree_arr[j + 1] = key;
    }
}

} // namespace

void solve(input_t &input, output_t &output)
{
    g_deadline = std::chrono::steady_clock::now() + TIME_LIMIT_MS;
    g_timeout.store(false, std::memory_order_relaxed);

    N = input.N;
    if (N <= 0 || N > MAX_N)
    {
        return;
    }

    for (int i = 0; i < N; ++i)
    {
        adj[i] = 0ULL;
        long long ww = 0;
        for (int j = 0; j < N; ++j)
        {
            if (i != j && input.A[i][j] != 0)
            {
                adj[i] |= (1ULL << j);
            }
        }
        for (int k = 0; k < P; ++k)
        {
            vp[i][k] = input.v[i][k];
            ww += vp[i][k];
        }
        w[i] = ww;
    }
    for (int i = N; i < MAX_N; ++i)
    {
        w[i] = 0;
    }
    for (int k = 0; k < P; ++k)
    {
        req[k] = input.r[k];
    }

    const uint64_t all = (N == 64) ? ~0ULL : ((1ULL << N) - 1ULL);

    for (int i = 0; i < N; ++i)
    {
        nadj[i] = (~adj[i]) & all & ~(1ULL << i);
    }

    build_weight_order(all);

    long long root_weight = 0;
    alignas(64) int32_t root_psum[P] = {};
    uint64_t t = all;
    while (t)
    {
        const int v = pop_lsb(t);
        root_weight += w[v];
        for (int k = 0; k < P; ++k)
        {
            root_psum[k] += vp[v][k];
        }
    }

    int root_deficit = 0;
    for (int k = 0; k < P; ++k)
    {
        if (root_psum[k] < req[k])
        {
            ++root_deficit;
        }
    }

    long long initial_best_T = -1;
    uint64_t initial_best_clique = 0ULL;

    // Fast initial incumbent: requirement-aware greedy (mode 1 only)
    for (int mode = 1; mode <= 1; ++mode)
    {
        const uint64_t gc = greedy_requirement_clique(all, mode);
        const long long gw = clique_weight(gc);
        if (gw > initial_best_T)
        {
            initial_best_T = gw;
            initial_best_clique = gc;
        }
    }

    g_best_T.store(initial_best_T, std::memory_order_relaxed);
    g_best_clique = initial_best_clique;

    if (root_deficit == 0)
    {
        long long local_best = g_best_T.load(std::memory_order_relaxed);
        uint64_t local_clique = g_best_clique;
        alignas(64) int32_t ps[P];
        std::memcpy(ps, root_psum, sizeof(ps));
        int d = root_deficit;
        branch_seq(all, root_weight, ps, d, local_best, local_clique);
        g_best_T.store(local_best, std::memory_order_relaxed);
        g_best_clique = local_clique;
    }

    uint64_t final_clique = g_best_clique;
    if (final_clique == 0ULL)
    {
        return;
    }

    int members[MAX_N];
    int mcount = 0;
    t = final_clique;
    while (t)
    {
        members[mcount++] = pop_lsb(t) + 1; // 1-indexed
    }
    std::sort(members, members + mcount);

    output.K_size = mcount;
    output.T = g_best_T.load(std::memory_order_relaxed);
    for (int i = 0; i < mcount; ++i)
    {
        output.members[i] = members[i];
    }
}
