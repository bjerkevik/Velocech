// velocech_p: velocech with coefficients in any prime field Z/p.
//
// Usage: velocech_p [--modulus p] <input_file> [output_file]
//
// The reduction is a template over the coefficient field, instantiated twice:
//   Z2  the code of velocech.cpp: bit-tree working columns, and no coefficients stored anywhere.
//   Zp  any prime p <= 65521, chosen at runtime. Coefficients are stored as uint16_t, and products
//       are reduced mod p with a precomputed reciprocal (Lemire's fastmod), so there are no divisions.
// main() picks the instantiation once, from --modulus. Everything geometric (crowded edges, the cofaces
// that are skipped, diamThreshold, ...) is shared, and does not depend on the field.
//
// Orientation (only matters for p > 2). An edge [a,b] with vertex indices a < b is oriented from a to b.
// Write (x,y) for the edge from x to y, so (x,y) = [x,y] if x < y and (x,y) = -[y,x] otherwise.
//   - A crowded edge [p,q] with obtuse point m satisfies [p,q] = (p,m) + (m,q) modulo the boundary of pmq.
//   - The coface pqr of [p,q] (p < q) has boundary (q,r) - (p,r) + (p,q), up to a sign, which does not matter.
// Stored representations are linear combinations of edges:
//   - pair form (edgeInfo1 >= -1): c1*edgeInfo1 + c2*edgeInfo2, where -1 means the term is absent.
//     The coefficients c1, c2 are kept in Zp::pairCoefs, indexed by the position of the edge.
//   - edgeInfo1 == -2: the column cols[edgeInfo2], whose entries carry their own coefficients.
// A new pivot m found in a column c*m + rest gets the representation m = -(1/c)*rest.

#include <iostream>
#include <vector>
#include <chrono>
#include <utility> // Required for std::pair
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include "phat_helper_functions.h"
#include <cstring>
#include "inputs.h"
#ifdef _OPENMP
#include <parallel/algorithm>
#endif
using namespace phat;

class edge;
// True iff the angle opposite the side with squared length c is clearly obtuse (a, b: the other two squared sides).
// Right angles and angles within rounding distance of a right angle count as acute. This matches perturbing
// each point by a tiny epsilon in its own new orthogonal direction, which adds 2*epsilon^2 to every squared
// distance, so right angles become acute and obtuse angles stay obtuse. The relative margin is far larger than
// the rounding error of sqDist (about (dim+2)*1e-16, relative), so an angle that is reported as obtuse really is
// obtuse. Treating an angle that is barely obtuse as acute is always safe: it only means less work is skipped.
// Without the margin, rounding can make the predicates contradict each other, e.g. all four angles of a
// slightly rotated square can test as obtuse, so that both diagonals count as crowded.
const double obtuseMargin = 1e-10;
const double diamMargin = 1e-10;   // relative; see obtuseMargin
inline bool obtuse(double a, double b, double c){ return a + b < c*(1 - obtuseMargin); }

std::vector<std::vector<double>> pointCloud;
std::vector<std::vector<uint16_t>> nborsSortedByDist;    // for each point p, the other points sorted by distance to p
std::vector<int32_t> edgeIndices;                          // edgeIndices[pairIndex(a, b)] = position of edge ab in edges

int dim;
std::vector<double> coords; // flat copy of pointCloud: point a is coords[a*dim .. a*dim+dim-1]
// For dim >= 8: four independent partial sums, so consecutive additions do not have to wait for each other.
// Optimization for very high-dimensional point clouds, where distance computation is a bottleneck.
// Kept out of line so that it does not affect how the simple loop for low dimensions below is compiled.
[[gnu::noinline]] double sqDistLong(const double* x, const double* y){
    double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int l = 0;
    for(; l + 4 <= dim; l += 4){
        const double d0 = x[l]-y[l], d1 = x[l+1]-y[l+1], d2 = x[l+2]-y[l+2], d3 = x[l+3]-y[l+3];
        s0 += d0*d0; s1 += d1*d1; s2 += d2*d2; s3 += d3*d3;
    }
    for(; l < dim; l++){
        const double d = x[l]-y[l];
        s0 += d*d;
    }
    return (s0 + s1) + (s2 + s3);
}
inline double sqDist(phat::index a, phat::index b){
    const double* x = &coords[a*dim];
    const double* y = &coords[b*dim];
    if(dim >= 8) return sqDistLong(x, y);
    double s = 0;
    for(int l=0; l<dim; l++){
        double d = x[l]-y[l];
        s += d*d;
    }
    return s;
}

int32_t noOfPoints;
phat::index noOfPairs;
// position of the pair {a, b} (a != b) in the list of all pairs i<j, ordered by i and then j
inline phat::index pairIndex(phat::index a, phat::index b){
    if(a > b) std::swap(a, b);
    return a*noOfPoints - a*(a+1)/2 + (b - a - 1);
}
phat::index H1pivotcounter = 0;

std::vector<edge> edges;
// Death times are only stored for edges that can die: the uncrowded edges that create an H1 class.
// All other edges (crowded, or killed in H0) have death time -1.
std::vector<double> deathTimes;
std::vector<int32_t> slotEdge;             // for each slot, the position of its edge in edges

class edge
{
    public:
        int32_t edgeInfo1;                     // during sorting, edgeInfo1 and edgeInfo2 hold the sort key
        int32_t edgeInfo2;
        int32_t slot;                          // index in deathTimes, or -1 for edges whose death time is always -1
        std::pair<uint16_t, uint16_t> points;
        double distance() const { return sqDist(points.first, points.second); }
        double deathTime() const { return slot < 0 ? -1.0 : deathTimes[slot]; }
        void setDeath(double d){ deathTimes[slot] = d; }
};

static_assert(sizeof(edge) == 16, "edge should be 16 bytes");

// Squared circumdiameter of a triangle with squared side lengths x, y, z.
// Let a <= b <= c be x, y, z sorted. The usual denominator xy + yz + zx - (x^2 + y^2 + z^2)/2 equals
// 2ab - t^2/2 with t = (b - c) + a. Evaluated as written, the expanded form subtracts terms of size L^4
// to get roughly l^2 L^2 for a thin acute triangle (short side l, long sides L), losing about (L/l)^2 in
// relative accuracy. For an acute triangle 0 < t <= a, so t^2 <= ab and there is no cancellation; b - c is
// exact (Sterbenz), so the result is within a few ulp of the exact value for the given inputs.
// Also called for right triangles and triangles that are barely obtuse (see obtuse()); there t <= 0, and the
// result is within a relative ~1e-20 of the longest side.
// The result is clamped to at least c, the longest side. For an acute triangle with an angle within delta of 90
// degrees, the true value exceeds c by only about delta^2 (relative), which is below double precision once delta is
// below ~1e-8, and the formula can then come out a few ulp below c. A triangle graded below one of its own
// edges breaks the filtration (an edge could then never die). The clamp also handles duplicate points: a
// zero-length side gives 0/0 = NaN, and std::max(c, NaN) is c.
// Sorting makes the result bit-identical for any order of the arguments, so a triangle gets the same
// grade from each of its edges. The sort uses min/max rather than swaps, which avoids mispredicted branches.
inline double circumDiamSq(double x, double y, double z){
    const double lo = std::min(x, y), hi = std::max(x, y);
    const double a = std::min(lo, z);                   // smallest
    const double c = std::max(hi, z);                   // largest
    const double b = std::max(lo, std::min(hi, z));     // middle
    const double t = (b - c) + a;
    return std::max(c, 2*a*b*c/(2*a*b - t*t/2));
}

// Squared diameter of the minimal enclosing ball of a triangle with squared side lengths x, y, z.
inline double triGrade(double x, double y, double z){
    const double m = std::max(x, std::max(y, z));
    if(2*m >= x + y + z) return m;   // right or obtuse: the longest side is a diameter
    return circumDiamSq(x, y, z);
}

// Skipping cofaces: since the boundary of the boundary of abcd is zero, the boundary of abd is a signed sum
// of the boundaries of abc, acd and bcd (with coefficients +-1, so this holds over any field). If those three
// triangles all have strictly lower grade than abd, then removing abd from the filtration does not change the
// space of boundaries at any grade, so the H1 barcode is unchanged, and abd does not need to be reduced.
// (Strictly lower grade makes the removals well-founded: a skipped triangle is never needed to justify skipping
// a triangle of lower or equal grade.)
// While going through the cofaces of an edge ab, the points c for which abc was reduced to zero are kept
// as candidates. To be safe against rounding (the grade of the same triangle computed from different
// edges can differ in the last bits), "strictly lower" is checked with a small relative margin.
const double skipMargin = 1 - 1e-12;
long long noOfSkipped = 0, noOfReduced = 0;

// While sorting, the squared length of an edge is kept in the first 8 bytes (edgeInfo1 and edgeInfo2, unused at that time).
inline void setSortKey(edge& e, double d){
    uint64_t b; std::memcpy(&b, &d, sizeof(double));
    e.edgeInfo1 = (int32_t)(uint32_t)b;
    e.edgeInfo2 = (int32_t)(uint32_t)(b >> 32);
}
inline double sortKey(const edge& e){
    const uint64_t b = (uint64_t)(uint32_t)e.edgeInfo1 | ((uint64_t)(uint32_t)e.edgeInfo2 << 32);
    double d; std::memcpy(&d, &b, sizeof(double)); return d;
}

//One long vector with an element for each pair i<j of point indices, sorted by sq distance.
void allSortedDistances() {
    edges.resize(noOfPairs);
    #pragma omp parallel for schedule(dynamic, 16)
    for (phat::index i=0; i < noOfPoints; i++){
        // position of pair (i, i+1) in the list of all pairs i<j
        phat::index ijCounter = i*noOfPoints - i*(i+1)/2;
        for (phat::index j=i+1; j < noOfPoints; j++){
            edge& e = edges[ijCounter];
            const double d = sqDist(i, j);
            setSortKey(e, d);
            e.slot = -1;
            e.points = {(uint16_t)i, (uint16_t)j};
            ijCounter ++;
        }
    }
    auto byDist = [](const edge& lhs, const edge& rhs) { return sortKey(lhs) < sortKey(rhs); };
    #ifdef _OPENMP
        // balanced quicksort sorts in place; the default parallel sort needs a full extra copy of edges
        __gnu_parallel::sort(edges.begin(), edges.end(), byDist, __gnu_parallel::balanced_quicksort_tag());
    #else
        std::sort(edges.begin(), edges.end(), byDist);
    #endif
    edgeIndices.resize(noOfPairs);
    #pragma omp parallel for
    for (phat::index k=0; k < noOfPairs; k++){
        edgeIndices[pairIndex(edges[k].points.first, edges[k].points.second)] = (int32_t)k;
    }
}

// For each point p, the list of all other points sorted by distance to p.
std::vector<std::vector<uint16_t>> sortedDistancesFromEachPoint() {
    std::vector<std::vector<uint16_t>> distFromEachPoint(noOfPoints);
    for(auto& v : distFromEachPoint) v.reserve(noOfPoints - 1);
    for(const edge& e : edges){
        const auto [a, b] = e.points;
        distFromEachPoint[a].push_back(b);
        distFromEachPoint[b].push_back(a);
    }
    return distFromEachPoint;
}

//////////////////////////////////////////////////////////////////////////////
////  Coefficient fields                                                  ////
//////////////////////////////////////////////////////////////////////////////
// A field F provides
//   C                 the type of a nonzero coefficient
//   Col               a stored column: entries (edge index and coefficient), sorted by increasing edge index
//   Work              a working column (see below)
//   one(), sign(b)    1, and +1 or -1 depending on b
//   mul(a, b), negInv(a) = -1/a
//   idx(entry), coef(entry), entry(m, c)
//   pc1(e), pc2(e), setPc(e, c1, c2): the coefficients of edgeInfo1 and edgeInfo2 of the edge at position e
// A working column w is a sparse vector indexed by edges, with fast access to its largest index:
//   isEmpty(), maxIndex(), addTerm(m, c): w += c*m, take(m): removes m and returns its coefficient,
//   addCol(col, c): w += c*col, getColAndClear(col), getCol(col): copies w to col and keeps it, clear().

// Z/2: the only nonzero coefficient is 1, so coefficients are an empty type and all arithmetic disappears.
struct One {};

class Z2Work {
    bit_tree_column b;
public:
    void init(phat::index n){ b.init(n); }
    bool isEmpty() const { return b.is_empty(); }
    phat::index maxIndex() const { return b.get_max_index(); }
    void addTerm(phat::index m, One){ b.add_index(m); }
    One take(phat::index m){ b.add_index(m); return One(); }
    void addCol(const column& col, One){ b.add_col(col); }
    void getColAndClear(column& out){ b.get_col_and_clear(out); }
    void getCol(column& out){ b.get_col(out); }
    void clear(){ b.clear(); }
};

struct Z2 {
    typedef One C;
    typedef column Col;
    typedef Z2Work Work;
    static One one(){ return One(); }
    static One sign(bool){ return One(); }
    static One mul(One, One){ return One(); }
    static One negInv(One){ return One(); }
    static phat::index idx(phat::index e){ return e; }
    static One coef(phat::index){ return One(); }
    static phat::index entry(phat::index m, One){ return m; }
    static One pc1(phat::index){ return One(); }
    static One pc2(phat::index){ return One(); }
    static void setPc(phat::index, One, One){}
};

// Z/p for a prime p chosen at runtime. Coefficients are kept in [1, p-1] (in [0, p-1] inside working columns).
struct ZpArith {
    static constexpr uint32_t maxModulus = 65521;   // the largest prime below 2^16: coefficients fit in uint16_t
    static inline uint32_t p = 2;
    static inline uint64_t M = 0;                   // ceil(2^64/p), for fastmod
    static inline std::vector<uint16_t> invTable;   // invTable[a] = 1/a mod p, for a in [1, p-1]
    static void setModulus(uint32_t modulus){
        p = modulus;
        M = UINT64_C(0xFFFFFFFFFFFFFFFF) / p + 1;
        invTable.assign(p, 0);
        invTable[1] = 1;
        for(uint32_t a = 2; a < p; a++){
            // p = (p/a)*a + p%a, so a * (-(p/a) / (p%a)) = 1 mod p
            invTable[a] = (uint16_t)((p - (uint64_t)(p/a) * invTable[p % a] % p) % p);
        }
    }
    // a mod p, for any 32-bit a (D. Lemire, O. Kaser, N. Kurz, "Faster remainder by direct computation", 2019).
    static uint32_t reduce(uint32_t a){
        const uint64_t lowbits = M * a;
        return (uint32_t)(((__uint128_t)lowbits * p) >> 64);
    }
    static uint32_t mul(uint32_t a, uint32_t b){ return reduce(a*b); }   // a, b < 2^16, so a*b fits in 32 bits
};

struct ZpEntry {
    int32_t idx;
    uint32_t c;
};

// Working column over Z/p: the coefficients are stored densely, and a bit tree keeps track of which ones are
// nonzero, so the largest index is found as fast as in the Z/2 version.
class ZpWork {
    bit_tree_column bits;
    std::vector<uint16_t> coef;
public:
    void init(phat::index n){ bits.init(n); coef.assign(n, 0); }
    bool isEmpty() const { return bits.is_empty(); }
    phat::index maxIndex() const { return bits.get_max_index(); }
    void addTerm(phat::index m, uint32_t c){
        const uint32_t old = coef[m];
        uint32_t s = old + c;
        if(s >= ZpArith::p) s -= ZpArith::p;
        coef[m] = (uint16_t)s;
        if(old == 0 || s == 0) bits.add_index(m);   // m entered or left the support (c != 0, so not both)
    }
    uint32_t take(phat::index m){
        const uint32_t c = coef[m];
        coef[m] = 0;
        bits.add_index(m);
        return c;
    }
    void addCol(const std::vector<ZpEntry>& col, uint32_t c){
        if(c == 1){
            for(const ZpEntry& e : col) addTerm(e.idx, e.c);
        }
        else{
            for(const ZpEntry& e : col) addTerm(e.idx, ZpArith::mul(e.c, c));
        }
    }
    void getColAndClear(std::vector<ZpEntry>& out){
        out.clear();
        while(!isEmpty()){
            const phat::index m = maxIndex();
            out.push_back({(int32_t)m, take(m)});
        }
        std::reverse(out.begin(), out.end());
    }
    void getCol(std::vector<ZpEntry>& out){
        getColAndClear(out);
        addCol(out, 1);
    }
    void clear(){
        while(!isEmpty()) take(maxIndex());
    }
};

struct Zp : ZpArith {
    typedef uint32_t C;
    typedef std::vector<ZpEntry> Col;
    typedef ZpWork Work;
    struct CoefPair { uint16_t c1, c2; };
    static inline std::vector<CoefPair> pairCoefs;   // coefficients of the pair form, for every edge
    static uint32_t one(){ return 1; }
    static uint32_t sign(bool positive){ return positive ? 1 : p - 1; }
    static uint32_t negInv(uint32_t a){ return p - invTable[a]; }
    static phat::index idx(const ZpEntry& e){ return e.idx; }
    static uint32_t coef(const ZpEntry& e){ return e.c; }
    static ZpEntry entry(phat::index m, uint32_t c){ return {(int32_t)m, c}; }
    static uint32_t pc1(phat::index e){ return pairCoefs[e].c1; }
    static uint32_t pc2(phat::index e){ return pairCoefs[e].c2; }
    static void setPc(phat::index e, uint32_t c1, uint32_t c2){ pairCoefs[e] = {(uint16_t)c1, (uint16_t)c2}; }
};

//////////////////////////////////////////////////////////////////////////////
////  The reduction, for a coefficient field F                            ////
//////////////////////////////////////////////////////////////////////////////
template<class F>
struct Solver {
    typedef typename F::C C;
    typedef typename F::Col Col;
    typedef typename F::Work Work;

    std::vector<Col> cols;     // columns of edges with edgeInfo1 == -2
    Work tempCol;              // used by simplifyUnc and threshForZeroingOut
    Work exhCol;               // used by exhaust

    Col& colm(const edge& e){ return cols[e.edgeInfo2]; }   // for edges with edgeInfo1 == -2
    static phat::index pos(const edge& e){ return &e - edges.data(); }

    void init(){
        tempCol.init(noOfPairs);
        exhCol.init(noOfPairs);
    }

    // w += c * (the representation of em), for an edge em in pair form, at position m.
    static void addPairRep(Work& w, const edge& em, phat::index m, C c){
        if(em.edgeInfo1 >= 0){
            w.addTerm(em.edgeInfo1, F::mul(c, F::pc1(m)));
        }
        if(em.edgeInfo2 >= 0){
            w.addTerm(em.edgeInfo2, F::mul(c, F::pc2(m)));
        }
    }

    // should only be called if e.edgeInfo1 >= -1
    void simplifyCrowded(edge& e){
        const phat::index ePos = pos(e);
        C c1 = F::pc1(ePos), c2 = F::pc2(ePos);
        double myDist = -1;   // distance, computed the first time it is needed
        auto validNow = [&](double t){
            if(t < 0) return true;
            if(myDist < 0) myDist = e.distance();
            return t <= myDist;
        };
        bool madeAChange = true;
        while(madeAChange){
            madeAChange = false;
            if(e.edgeInfo1 >= 0 && validNow(edges[e.edgeInfo1].deathTime())){
                const phat::index aPos = e.edgeInfo1;
                edge& edgeA = edges[aPos];
                if(edgeA.edgeInfo1 == -1){
                    e.edgeInfo1 = edgeA.edgeInfo2;
                    c1 = F::mul(c1, F::pc2(aPos));
                    madeAChange = true;
                }
                else if(edgeA.edgeInfo1 == -2){
                    const Col& colA = colm(edgeA);
                    if(colA.size() == 0){
                        e.edgeInfo1 = -1;
                        madeAChange = true;
                    }
                    if(colA.size() == 1){
                        e.edgeInfo1 = F::idx(colA[0]);
                        c1 = F::mul(c1, F::coef(colA[0]));
                        madeAChange = true;
                    }
                }
                else if(edgeA.edgeInfo2 == -1){
                    e.edgeInfo1 = edgeA.edgeInfo1;
                    c1 = F::mul(c1, F::pc1(aPos));
                    madeAChange = true;
                }
                else if(e.edgeInfo2 == -1 && edgeA.edgeInfo1 >= -1){
                    e.edgeInfo1 = edgeA.edgeInfo1;
                    e.edgeInfo2 = edgeA.edgeInfo2;
                    c2 = F::mul(c1, F::pc2(aPos));
                    c1 = F::mul(c1, F::pc1(aPos));
                    madeAChange = true;
                }
            }
            if(e.edgeInfo2 >= 0 && validNow(edges[e.edgeInfo2].deathTime())){
                const phat::index bPos = e.edgeInfo2;
                edge& edgeB = edges[bPos];
                if(edgeB.edgeInfo1 == -1){
                    e.edgeInfo2 = edgeB.edgeInfo2;
                    c2 = F::mul(c2, F::pc2(bPos));
                    madeAChange = true;
                }
                else if(edgeB.edgeInfo1 == -2){
                    const Col& colB = colm(edgeB);
                    if(colB.size() == 0){
                        e.edgeInfo2 = -1;
                        madeAChange = true;
                    }
                    if(colB.size() == 1){
                        e.edgeInfo2 = F::idx(colB[0]);
                        c2 = F::mul(c2, F::coef(colB[0]));
                        madeAChange = true;
                    }
                }
                else if(edgeB.edgeInfo2 == -1){
                    e.edgeInfo2 = edgeB.edgeInfo1;
                    c2 = F::mul(c2, F::pc1(bPos));
                    madeAChange = true;
                }
                else if(e.edgeInfo1 == -1 && edgeB.edgeInfo1 >= -1){
                    e.edgeInfo1 = edgeB.edgeInfo1;
                    e.edgeInfo2 = edgeB.edgeInfo2;
                    c1 = F::mul(c2, F::pc1(bPos));
                    c2 = F::mul(c2, F::pc2(bPos));
                    madeAChange = true;
                }
            }
        }
        F::setPc(ePos, c1, c2);
    }

    //returns true iff the edge e = pq is uncrowded
    bool computemu(edge& e, phat::index pIndex, phat::index qIndex){
        const double distance = sqDist(pIndex, qIndex);
        for (phat::index m : nborsSortedByDist[pIndex]){
            if (m == qIndex) {
                e.edgeInfo1 = -3;
                e.edgeInfo2 = 0;   // must not be -1 for uncrowded edges (see simplifyCrowded)
                return true;
            }
            if(obtuse(sqDist(pIndex, m), sqDist(m, qIndex), distance)) {
                e.edgeInfo1 = edgeIndices[pairIndex(m, pIndex)];
                e.edgeInfo2 = edgeIndices[pairIndex(m, qIndex)];
                // [p,q] = (p,m) + (m,q), and p < q (see the orientation note at the top)
                F::setPc(pos(e), F::sign(pIndex < m), F::sign(m < qIndex));
                return false;
            }
        }
        // never reached, because m == qIndex for some m
        e.edgeInfo1 = -3;
        e.edgeInfo2 = 0;
        return true;
    }

    // Should only be called when edgeInfo1 == -2: this edge is uncrowded and dead, and its representation
    // has more than two entries, stored in cols. Assumes columns are stored without the max el.
    void simplifyUnc(edge& e){
        Col& col = colm(e);
        if(col.empty()){
            return;
        }
        const phat::index mPos = F::idx(col.back());
        const edge& edgeM = edges[mPos];
        // Stop if edgeM is uncrowded and still alive (edgeInfo1 == -3), or if
        // the column of edgeM is to the right of that of this edge, so we cannot add it.
        if(edgeM.edgeInfo1 == -3 || edgeM.deathTime() > e.deathTime()){
            return;
        }
        const C cM = F::coef(col.back());
        col.pop_back();
        if(edgeM.edgeInfo1 == -1 && edgeM.edgeInfo2 == -1){
            return;
        }
        tempCol.addCol(col, F::one());
        if(edgeM.edgeInfo1 == -2){
            tempCol.addCol(colm(edgeM), cM);
        }
        else{
            addPairRep(tempCol, edgeM, mPos, cM);
        }
        tempCol.getColAndClear(col);
    }

    // col (times mult) represents an edge at all times >= d (a column about to be stored for an edge that dies at time d).
    // Rewrites col so that none of its entries can be expanded at time d: every entry that is crowded, zero,
    // or an uncrowded edge that died at time <= d is replaced by its own representation, recursively.
    // Each remaining entry is an uncrowded edge that is alive or dies later than d.
    // Such columns are added many times later (always at times >= d), and without this the same
    // expansions would be repeated every time. The result is in increasing order, like get_col.
    void exhaust(Col& col, double d, C mult){
        if(col.empty()) return;
        exhCol.addCol(col, mult);
        Col kept;
        while(!exhCol.isEmpty()){
            const phat::index m = exhCol.maxIndex();
            const C c = exhCol.take(m);
            edge& em = edges[m];
            if(em.edgeInfo1 >= -1 && em.deathTime() <= d){
                simplifyCrowded(em);
                addPairRep(exhCol, em, m, c);
            }
            else if(em.edgeInfo1 == -2 && em.deathTime() <= d){
                simplifyUnc(em);
                exhCol.addCol(colm(em), c);
            }
            else{
                kept.push_back(F::entry(m, c));   // the largest remaining entry is final: later expansions only add smaller indices
            }
        }
        std::reverse(kept.begin(), kept.end());
        col.swap(kept);
    }

    // Stores col as the new representation of em: in pair form if it has at most two entries, in cols otherwise.
    // Only for edges that do not have a column in cols yet.
    void storeRep(edge& em, Col& col){
        const phat::index m = pos(em);
        if(col.size() == 0){
            em.edgeInfo1 = -1;
            em.edgeInfo2 = -1;
        }
        else if(col.size() == 1){
            em.edgeInfo1 = (int32_t)F::idx(col[0]);
            em.edgeInfo2 = -1;
            F::setPc(m, F::coef(col[0]), F::one());
        }
        else if(col.size() == 2){
            em.edgeInfo1 = (int32_t)F::idx(col[0]);
            em.edgeInfo2 = (int32_t)F::idx(col[1]);
            F::setPc(m, F::coef(col[0]), F::coef(col[1]));
        }
        else{
            em.edgeInfo1 = -2;
            em.edgeInfo2 = (int32_t)cols.size();
            cols.push_back(std::move(col));
        }
    }

    // Reduces w at time deathT.
    // If doNotTouchOtherColumns: returns true iff w is reduced to 0. Stops and returns false at the first
    //   entry that cannot be expanded at time deathT, leaving w nonempty.
    // If !doNotTouchOtherColumns: w is always empty on return. Returns true iff some edge got a new
    //   death time (a new pivot, or a swap with an edge that died later than deathT).
    // deathT is in/out: a swap increases it. In both modes, other edges may have their stored representations
    // rewritten by simplifyCrowded/simplifyUnc; this does not change what they represent or their death times.
    bool reduceUnc(Work* w, double& deathT, bool doNotTouchOtherColumns){
        bool returnVal = false;
        while(!w->isEmpty()){
            const phat::index m = w->maxIndex();
            edge& em = edges[m];
            // m is stored as a pair (crowded, or uncrowded and dead with at most two entries)
            if(em.edgeInfo1 >= -1 && em.deathTime() <= deathT){
                const C c = w->take(m);
                simplifyCrowded(em);
                addPairRep(*w, em, m, c);
                continue;
            }
            // add column of m normally
            if(em.edgeInfo1 == -2 && em.deathTime() <= deathT){
                const C c = w->take(m);
                simplifyUnc(em);
                w->addCol(colm(em), c);
                continue;
            }
            if(doNotTouchOtherColumns){
                return false;
            }
            // w = c*m + rest. From time deathT on, m = mult*rest.
            const C c = w->take(m);
            const C mult = F::negInv(c);
            // found new pivot
            if(em.edgeInfo1 == -3){
                em.setDeath(deathT);
                Col col;
                w->getColAndClear(col);
                exhaust(col, deathT, mult);
                storeRep(em, col);
                return true;
            }
            // swap with column that has later deathTime
            if(em.deathTime() > deathT){
                returnVal = true;
                const double temp = em.deathTime();
                em.setDeath(deathT);
                deathT = temp;
                Col tempcol;
                w->getCol(tempcol);
                exhaust(tempcol, em.deathTime(), mult);   // m's new representation is valid from its new death time
                // The old representation r of m (valid from time temp) gives the relation m - r, and
                // rest + c*r = (c*m + rest) - c*(m - r) holds from time temp on: continue with it.
                const bool hadCol = (em.edgeInfo1 == -2);
                if(hadCol){
                    w->addCol(colm(em), c);
                }
                else{
                    addPairRep(*w, em, m, c);
                }
                if(tempcol.size() > 2){
                    if(!hadCol){                       // needs a new slot
                        em.edgeInfo2 = (int32_t)cols.size();
                        cols.emplace_back();
                    }
                    em.edgeInfo1 = -2;
                    std::swap(colm(em), tempcol);
                }
                else{
                    if(hadCol){
                        Col().swap(colm(em));          // free the old column before edgeInfo2 is overwritten
                    }
                    storeRep(em, tempcol);
                }
            }
        }
        if(!doNotTouchOtherColumns){
            return returnVal;
        }
        return true;
    }

    double threshForZeroingOut(phat::index i){
        double thresh = -INFINITY;
        tempCol.clear();
        tempCol.addTerm(i, F::one());
        while(!tempCol.isEmpty()){
            const phat::index m = tempCol.maxIndex();
            const edge& em = edges[m];
            // m crowded
            if(em.edgeInfo1 >= -1){
                const C c = tempCol.take(m);
                addPairRep(tempCol, em, m, c);
                thresh = std::max(thresh, em.deathTime());
                continue;
            }
            // add column of m normally
            if(em.edgeInfo1 == -2){
                const C c = tempCol.take(m);
                tempCol.addCol(colm(em), c);
                thresh = std::max(thresh, em.deathTime());
                continue;
            }
            tempCol.clear();
            return INFINITY;
        }
        tempCol.clear();
        return thresh;
    }

    std::vector<std::pair<double, double>> H1barcode(){
        std::vector<std::pair<phat::index, phat::index>> columnsH0(noOfPoints, std::pair<phat::index, phat::index>{-1, -1});
        for(phat::index k=0; k < noOfPairs; k++){
            edge& edg = edges[k];
            const auto [p, q] = edg.points;
            if(!computemu(edg, p, q)){
                // edge k is crowded
                continue;
            }
            int pivot = q;
            int nonpivot = p;
            while(true){
                //If the pivot is already a pivot for an earlier column
                if(columnsH0[pivot].second != -1){
                    int otherNonpivot = columnsH0[pivot].first;
                    if(nonpivot == otherNonpivot){
                        //the column goes to zero; this means edge #i contributes to H1
                        H1pivotcounter++;
                        edg.slot = (int32_t)deathTimes.size();
                        deathTimes.push_back(-1);
                        slotEdge.push_back((int32_t)k);

                        break;
                    }
                    pivot = std::max(nonpivot, otherNonpivot);
                    nonpivot = std::min(nonpivot, otherNonpivot);
                }
                else{
                    //haven't seen this pivot before, so store the reduced column and move on
                    columnsH0[pivot] = {nonpivot, pivot};
                    //the edge is dead (so can be ignored when computing H1)
                    edg.edgeInfo1 = -1;
                    edg.edgeInfo2 = -1;
                    break;
                }
            }
        }
        /////////////////////////////////////
        ////         Computing H1        ////
        /////////////////////////////////////
        std::vector<std::pair<double, double>> barcode(H1pivotcounter);
        // Working column, first for the edge itself and then for each of its cofaces (never both at once).
        Work work;
        work.init(noOfPairs);
        struct Cand { int32_t c; double g, pc, qc; };   // c, grade of pqc, |pc|^2, |qc|^2
        std::vector<Cand> zeroCofaces;   // candidates c: cofaces pqc of the current edge pq that reduced to zero
        phat::index i = -1;
        for(edge& edg : edges){
            i++;
            double pq = edg.distance();
            work.addTerm(i, F::one());
            if(reduceUnc(&work, pq, true)){
                edg.edgeInfo1 = -1;
                edg.edgeInfo2 = -1;
                continue;
            }
            const phat::index pIndex = edg.points.first;
            const phat::index qIndex = edg.points.second;
            Col columnSingleEdge;
            work.getColAndClear(columnSingleEdge);
            double threshold = threshForZeroingOut(i);
            double diamThreshold = 0;
            zeroCofaces.clear();
            ////////////////////////////////////////////
            ////  Go through the cofaces of edge i  ////
            ////////////////////////////////////////////
            const std::vector<uint16_t>& nborsP = nborsSortedByDist[pIndex];
            for(phat::index j=0; j < (phat::index)nborsP.size(); j++){
                const phat::index rIndex = nborsP[j];
                if(rIndex == qIndex){
                    continue;
                }
                //////////////////////////////////////////////////////////////////////////
                ////  A bunch of geometric checks that may allow skipping iterations  ////
                //////////////////////////////////////////////////////////////////////////
                const double pr = sqDist(pIndex, rIndex);
                const double qr = sqDist(qIndex, rIndex);
                // If the triangle is obtuse at p or q, it's crowded, so we can skip it (see obtuse()).
                if(obtuse(pq, pr, qr) || obtuse(pq, qr, pr)){
                    continue;
                }
                // this is the square of the diameter of the circumcircle of pqr
                double pqrDiameter = circumDiamSq(pq, pr, qr);
                if(obtuse(pr, qr, pq)){
                    // r is in the min enclosing ball of {p,q}. One can prove that any uncrowded
                    // pqs that doesn't reduce to 0 has larger circumdiameter than pqr.
                    diamThreshold = std::max(diamThreshold, pqrDiameter);
                    if(threshold < diamThreshold*(1 - diamMargin)){
                        break;
                    }
                    continue;
                }
                if(pqrDiameter < diamThreshold*(1 - diamMargin)){
                    continue;
                }
                if(pr > threshold){
                    break;
                }
                if(pqrDiameter > threshold){
                    continue;
                }
                ////////////////////////////////////////////////////////////
                ////  Done with geometry, the rest is column reduction  ////
                ////////////////////////////////////////////////////////////
                // work is empty
                // Skip pqr if some earlier zero coface pqc has pqc, prc and qrc all of strictly lower grade (see skipMargin).
                // The most recent candidates are tried first, since they are the most likely to work.
                {
                    const double gMax = pqrDiameter*skipMargin;
                    bool skip = false;
                    for(int t = (int)zeroCofaces.size() - 1; t >= 0; t--){
                        const Cand& cand = zeroCofaces[t];
                        if(!(cand.g < gMax)) continue;
                        const double cr = sqDist(cand.c, rIndex);
                        if(triGrade(cand.pc, cr, pr) < gMax && triGrade(cand.qc, cr, qr) < gMax){
                            skip = true;
                            break;
                        }
                    }
                    if(skip){
                        noOfSkipped++;
                        continue;
                    }
                    noOfReduced++;
                }
                phat::index prIndex = edgeIndices[pairIndex(pIndex, rIndex)];
                phat::index qrIndex = edgeIndices[pairIndex(qIndex, rIndex)];
                // boundary of pqr: (q,r) - (p,r) + (p,q), with [p,q] replaced by columnSingleEdge
                work.addTerm(prIndex, F::sign(rIndex < pIndex));
                work.addTerm(qrIndex, F::sign(qIndex < rIndex));
                work.addCol(columnSingleEdge, F::one());
                const bool changedSomething = reduceUnc(&work, pqrDiameter, false);
                if(!changedSomething){
                    zeroCofaces.push_back({(int32_t)rIndex, pqrDiameter, pr, qr});
                }
                if(changedSomething){
                    threshold = threshForZeroingOut(i);
                    if(threshold < diamThreshold*(1 - diamMargin)){
                        break;
                    }
                }
            }
        }
        for(phat::index i=0; i < H1pivotcounter; i++){
            barcode[i] = {edges[slotEdge[i]].distance(), deathTimes[i]};
        }
        return barcode;
    }
};

//////////////////////////////////////////////////////////////////////////////
////  Command line                                                        ////
//////////////////////////////////////////////////////////////////////////////
void printHelpAndExit(const char* programName){
    std::cerr << "Usage: " << programName << " [--modulus p] <input_file> [output_file]\n"
              << "\n"
              << "--modulus p: compute homology with coefficients in Z/p, for a prime p <= " << ZpArith::maxModulus << ".\n"
              << "             Default 2. p = 2 runs the dedicated Z/2 code.\n"
              << "--generic:   use the general Z/p code even for p = 2 (for testing).\n"
              << "input_file:  an ascii point cloud: the first line is the ambient dimension d;\n"
              << "             every following line is one point given by d coordinates,\n"
              << "             separated by spaces, tabs or commas.\n"
              << "             Empty lines and lines starting with '#' are ignored.\n"
              << "output_file: optional. Each line is one H1 bar 'birth^2 death^2' (squared Cech diameters).\n"
              << "             If omitted, the bars are written to standard output.\n";
    std::exit(1);
}

bool isPrime(uint32_t n){
    if(n < 2) return false;
    for(uint32_t d = 2; d*d <= n; d++){
        if(n % d == 0) return false;
    }
    return true;
}

template<class F>
std::vector<std::pair<double, double>> runSolver(){
    Solver<F> solver;
    solver.init();
    return solver.H1barcode();
}

int main(int argc, char** argv) {
    std::string input_filename, output_filename;
    uint32_t modulus = 2;
    bool generic = false;
    std::vector<std::string> positional;
    for(int a = 1; a < argc; a++){
        const std::string arg = argv[a];
        if(arg == "-h" || arg == "--help"){
            printHelpAndExit(argv[0]);
        }
        else if(arg == "--modulus" || arg == "-m"){
            if(a + 1 >= argc) printHelpAndExit(argv[0]);
            const std::string value = argv[++a];
            char* end = nullptr;
            const unsigned long v = std::strtoul(value.c_str(), &end, 10);
            if(value.empty() || *end != '\0' || v > ZpArith::maxModulus || !isPrime((uint32_t)v)){
                std::cerr << "Error: the modulus must be a prime <= " << ZpArith::maxModulus << ", got '" << value << "'\n";
                return 1;
            }
            modulus = (uint32_t)v;
        }
        else if(arg == "--generic"){
            generic = true;
        }
        else{
            positional.push_back(arg);
        }
    }
    if(positional.size() < 1 || positional.size() > 2) printHelpAndExit(argv[0]);
    input_filename = positional[0];
    if(positional.size() == 2) output_filename = positional[1];

    if(!load_ascii(input_filename, pointCloud, dim)){
        return 1;
    }
    if(pointCloud.size() < 2 || pointCloud.size() > 65536){
        std::cerr << "Error: need between 2 and 65536 points, got " << pointCloud.size() << "\n";
        return 1;
    }
    noOfPoints = (int32_t)pointCloud.size();
    noOfPairs = (phat::index)noOfPoints*(noOfPoints-1)/2;
    // Timing goes to std::cerr, so that standard output contains only the barcode.
    std::cerr << noOfPoints << " points in dimension " << dim << ", coefficients in Z/" << modulus
              << ((modulus == 2 && !generic) ? "" : " (general code)") << "\n";
    coords.resize((size_t)noOfPoints*dim);
    for(int a=0; a<noOfPoints; a++) for(int l=0; l<dim; l++) coords[(size_t)a*dim+l] = pointCloud[a][l];
    auto start = std::chrono::steady_clock::now();
    allSortedDistances();
    nborsSortedByDist = sortedDistancesFromEachPoint();
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> firstTime = end - start;
    std::cerr << "Time for distances: " << firstTime.count() << " seconds\n";
    auto start2 = std::chrono::steady_clock::now();
    std::vector<std::pair<double, double>> barcode;
    if(modulus == 2 && !generic){
        barcode = runSolver<Z2>();
    }
    else{
        Zp::setModulus(modulus);
        Zp::pairCoefs.assign(noOfPairs, Zp::CoefPair{1, 1});
        barcode = runSolver<Zp>();
    }
    auto end2 = std::chrono::steady_clock::now();
    std::chrono::duration<double> secondTime = end2 - start2;
    std::cerr << "Time after computing distances: " << secondTime.count() << " seconds\n";
    std::cerr << "Cofaces skipped: " << noOfSkipped << ", reduced: " << noOfReduced << "\n";

    // Bars are ((birth diameter)^2, (death diameter)^2): squared Čech diameters. A death of -1 (never killed) is written as 'inf'.
    if(!write_barcode(output_filename, barcode)){
        return 1;
    }
    return 0;
}
