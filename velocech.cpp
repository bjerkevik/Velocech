#include <iostream>
#include <vector>
#include <chrono>
#include <utility> // Required for std::pair
#include <algorithm>
#include <cmath>
#include <limits>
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
inline double sqDistCoords(phat::index a, phat::index b){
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
// In dimension >= 16 (if it fits in memory), all squared distances are computed once and stored (see main): a coface
// loop then reads two rows of this matrix instead of computing long sums. The values are those of sqDistCoords
// (sqDistLong is not inlined, so its rounding is the same everywhere). In loops, the point that stays fixed should be
// the first argument, so that the reads go along one row. With the matrix, a 2000-point cloud in dimension 20 ran
// about 25% faster, and a 1000-point cloud in dimension 100 about 5 times faster; in dimension 10 it was slower.
std::vector<double> distMatrix;
phat::index distStride = 0;   // 0 if there is no matrix
inline double sqDist(phat::index a, phat::index b){
    if(distStride) return distMatrix[a*distStride + b];
    return sqDistCoords(a, b);
}

int32_t noOfPoints;
phat::index noOfPairs;
// position of the pair {a, b} (a != b) in the list of all pairs i<j, ordered by i and then j
inline phat::index pairIndex(phat::index a, phat::index b){
    if(a > b) std::swap(a, b);
    return a*noOfPoints - a*(a+1)/2 + (b - a - 1);
}
bit_tree_column tempCol;
phat::index H1pivotcounter = 0;

std::vector<edge> edges;
// Death times are only stored for edges that can die: the uncrowded edges that create an H1 class.
// All other edges (crowded, or killed in H0) have death time -1.
std::vector<double> deathTimes;
std::vector<int32_t> slotEdge;             // for each slot, the position of its edge in edges
std::vector<column> cols;                  // columns of edges with edgeInfo1 == -2
#define COLM(e) (cols[(e).edgeInfo2])      // for those edges, edgeInfo2 is the slot in cols

class edge
{
    protected:
    public:
        int32_t edgeInfo1;                     // during sorting, edgeInfo1 and edgeInfo2 hold the sort key
        int32_t edgeInfo2;
        int32_t slot;                          // index in deathTimes, or -1 for edges whose death time is always -1
        std::pair<uint16_t, uint16_t> points;
        double distance() const { return sqDist(points.first, points.second); }
        double deathTime() const { return slot < 0 ? -1.0 : deathTimes[slot]; }
        void setDeath(double d){ deathTimes[slot] = d; }
        
        // should only be called if edgeInfo1 >= -1
        void simplifyCrowded(){
            double myDist = -1;   // distance, computed the first time it is needed
            auto validNow = [&](double t){
                if(t < 0) return true;
                if(myDist < 0) myDist = distance();
                return t <= myDist;
            };
            bool madeAChange = true;
            while(madeAChange){
                madeAChange = false;
                if(edgeInfo1 >= 0 && validNow(edges[edgeInfo1].deathTime())){
                    edge& edgeA = edges[edgeInfo1];
                    if(edgeA.edgeInfo1 == -1){
                        edgeInfo1 = edgeA.edgeInfo2;
                        madeAChange = true;
                    }
                    else if(edgeA.edgeInfo1 == -2){
                        if(COLM(edgeA).size() == 0){
                            edgeInfo1 = -1;
                            madeAChange = true;
                        }
                        if(COLM(edgeA).size() == 1){
                            edgeInfo1 = COLM(edgeA)[0];
                            madeAChange = true;
                        }
                    }
                    else if(edgeA.edgeInfo2 == -1){
                        edgeInfo1 = edgeA.edgeInfo1;
                        madeAChange = true;
                    }
                    else if(edgeInfo2 == -1 && edgeA.edgeInfo1 >= -1){
                        edgeInfo1 = edgeA.edgeInfo1;
                        edgeInfo2 = edgeA.edgeInfo2;
                        madeAChange = true;
                    }
                }
                if(edgeInfo2 >= 0 && validNow(edges[edgeInfo2].deathTime())){
                    edge& edgeB = edges[edgeInfo2];
                    if(edgeB.edgeInfo1 == -1){
                        edgeInfo2 = edgeB.edgeInfo2;
                        madeAChange = true;
                    }
                    else if(edgeB.edgeInfo1 == -2){
                        if(COLM(edgeB).size() == 0){
                            edgeInfo2 = -1;
                            madeAChange = true;
                        }
                        if(COLM(edgeB).size() == 1){
                            edgeInfo2 = COLM(edgeB)[0];
                            madeAChange = true;
                        }
                    }
                    else if(edgeB.edgeInfo2 == -1){
                        edgeInfo2 = edgeB.edgeInfo1;
                        madeAChange = true;
                    }
                    else if(edgeInfo1 == -1 && edgeB.edgeInfo1 >= -1){
                        edgeInfo1 = edgeB.edgeInfo1;
                        edgeInfo2 = edgeB.edgeInfo2;
                        madeAChange = true;
                    }
                }
            }
        }
        //returns true iff edge i is uncrowded
        bool computemu(phat::index pIndex, phat::index qIndex){
            const double distance = sqDist(pIndex, qIndex);
            for (phat::index m : nborsSortedByDist[pIndex]){
                if (m == qIndex) {
                    edgeInfo1 = -3;
                    edgeInfo2 = 0;   // must not be -1 for uncrowded edges (see simplifyCrowded)
                    return true;
                }
                // sqDist(qIndex, m), not sqDist(m, qIndex): with the distance matrix, this reads along row q instead of
                // jumping to a new row for every m (the values are the same, since x-y and y-x have the same squares)
                if(obtuse(sqDist(pIndex, m), sqDist(qIndex, m), distance)) {
                    edgeInfo1 = edgeIndices[pairIndex(m, pIndex)];
                    edgeInfo2 = edgeIndices[pairIndex(m, qIndex)];
                    return false;
                }
            }
            // never reached, because m == qIndex for some m
            edgeInfo1 = -3;
            edgeInfo2 = 0;
            return true;
        }

        // Should only be called when edgeInfo1 == -2: this edge is uncrowded and dead, and its representation
        // has more than two entries, stored in cols. Assumes columns are stored without the max el.
        void simplifyUnc(){
            if(COLM(*this).empty()){
                return;
            }
            const edge& edgeM = edges[COLM(*this).back()];
            // Stop if edgeM is uncrowded and still alive (edgeInfo1 == -3), or if
            // the column of edgeM is to the right of that of this edge, so we cannot add it.
            if(edgeM.edgeInfo1 == -3 || edgeM.deathTime() > deathTime()){
                return;
            }
            COLM(*this).pop_back();
            if(edgeM.edgeInfo1 == -1 && edgeM.edgeInfo2 == -1){
                return;
            }
            tempCol.add_col(COLM(*this));
            if(edgeM.edgeInfo1 == -2){
                tempCol.add_col(COLM(edgeM));
            }
            else{
                if(edgeM.edgeInfo1 >= 0){
                    tempCol.add_index(edgeM.edgeInfo1);
                }
                if(edgeM.edgeInfo2 >= 0){
                    tempCol.add_index(edgeM.edgeInfo2);
                }
            }
            tempCol.get_col_and_clear(COLM(*this));
        }
};

// Used by exhaust().
bit_tree_column exhCol;

// col represents an edge at all times >= d (a column about to be stored for an edge that dies at time d).
// Rewrites col so that none of its entries can be expanded at time d: every entry that is crowded, zero,
// or an uncrowded edge that died at time <= d is replaced by its own representation, recursively.
// Each remaining entry is an uncrowded edge that is alive or dies later than d.
// Such columns are added many times later (always at times >= d), and without this the same
// expansions would be repeated every time. The result is in increasing order, like get_col.
void exhaust(column& col, double d){
    if(col.empty()) return;
    exhCol.add_col(col);
    column kept;
    while(!exhCol.is_empty()){
        const phat::index m = exhCol.get_max_index();
        exhCol.add_index(m);   // remove m
        edge& em = edges[m];
        if(em.edgeInfo1 >= -1 && em.deathTime() <= d){
            em.simplifyCrowded();
            if(em.edgeInfo1 >= 0) exhCol.add_index(em.edgeInfo1);
            if(em.edgeInfo2 >= 0) exhCol.add_index(em.edgeInfo2);
        }
        else if(em.edgeInfo1 == -2 && em.deathTime() <= d){
            em.simplifyUnc();
            exhCol.add_col(COLM(em));
        }
        else{
            kept.push_back(m);   // the largest remaining entry is final: later expansions only add smaller indices
        }
    }
    std::reverse(kept.begin(), kept.end());
    col.swap(kept);
}

static_assert(sizeof(edge) == 16, "edge should be 16 bytes");

// Reduces bitCol at time deathT.
// If doNotTouchOtherColumns: returns true iff bitCol is reduced to 0. Stops and returns false at the first
//   entry that cannot be expanded at time deathT, leaving bitCol nonempty.
// If !doNotTouchOtherColumns: bitCol is always empty on return. Returns true iff some edge got a new
//   death time (a new pivot, or a swap with an edge that died later than deathT).
// deathT is in/out: a swap increases it. In both modes, other edges may have their stored representations
// rewritten by simplifyCrowded/simplifyUnc; this does not change what they represent or their death times.
bool reduceUnc(bit_tree_column* bitCol, double& deathT, bool doNotTouchOtherColumns){
    bool returnVal = false;
    while(!bitCol->is_empty()){
        phat::index m = bitCol->get_max_index();
        // m is stored as a pair (crowded, or uncrowded and dead with at most two entries)
        if(edges[m].edgeInfo1 >= -1 && edges[m].deathTime() <= deathT){
            bitCol->add_index(m);
            edges[m].simplifyCrowded();
            if(edges[m].edgeInfo1 >= 0){
                bitCol->add_index(edges[m].edgeInfo1);
            }
            if(edges[m].edgeInfo2 >= 0){
                bitCol->add_index(edges[m].edgeInfo2);
            }
            continue;
        }
        // add column of m normally
        if(edges[m].edgeInfo1 == -2 && edges[m].deathTime() <= deathT){
            bitCol->add_index(m);
            edges[m].simplifyUnc();
            bitCol->add_col(COLM(edges[m]));
            continue;
        }
        if(doNotTouchOtherColumns){
            return false;
        }
        bitCol->add_index(m);
        // found new pivot
        if(edges[m].edgeInfo1 == -3){
            edges[m].setDeath(deathT);
            column col;
            (*bitCol).get_col_and_clear(col);
            exhaust(col, deathT);
            if(col.size() == 0){
                edges[m].edgeInfo1 = -1;
                edges[m].edgeInfo2 = -1;
            }
            else if(col.size() == 1){
                edges[m].edgeInfo1 = col[0];
                edges[m].edgeInfo2 = -1;
            }
            else if(col.size() == 2){
                edges[m].edgeInfo1 = col[0];
                edges[m].edgeInfo2 = col[1];
            }
            else{
                edges[m].edgeInfo1 = -2;
                edges[m].edgeInfo2 = (int32_t)cols.size();
                cols.push_back(std::move(col));
            }
            return true;
        }
        // swap with column that has later deathTime
        if(edges[m].deathTime() > deathT){
            returnVal = true;
            const double temp = edges[m].deathTime();
            edges[m].setDeath(deathT);
            deathT = temp;
            column tempcol;
            bitCol->get_col(tempcol);
            exhaust(tempcol, edges[m].deathTime());   // m's new representation is valid from its new death time
            const bool hadCol = (edges[m].edgeInfo1 == -2);
            if(hadCol){
                bitCol->add_col(COLM(edges[m]));
            }
            else{
                if(edges[m].edgeInfo1 >= 0){
                    bitCol->add_index(edges[m].edgeInfo1);
                }
                if(edges[m].edgeInfo2 >= 0){
                    bitCol->add_index(edges[m].edgeInfo2);
                }
            }
            if(tempcol.size() > 2){
                if(!hadCol){                       // needs a new slot
                    edges[m].edgeInfo2 = (int32_t)cols.size();
                    cols.emplace_back();
                }
                edges[m].edgeInfo1 = -2;
                std::swap(COLM(edges[m]), tempcol);
            }
            else{
                if(hadCol){
                    column().swap(COLM(edges[m])); // free the old column before edgeInfo2 is overwritten
                }
                if(tempcol.size() == 0){
                    edges[m].edgeInfo1 = -1;
                    edges[m].edgeInfo2 = -1;
                }
                else if(tempcol.size() == 1){
                    edges[m].edgeInfo1 = tempcol[0];
                    edges[m].edgeInfo2 = -1;
                }
                else{
                    edges[m].edgeInfo1 = tempcol[0];
                    edges[m].edgeInfo2 = tempcol[1];
                }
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
    tempCol.add_index(i);
    while(!tempCol.is_empty()){
        phat::index m = tempCol.get_max_index();
        // m crowded
        if(edges[m].edgeInfo1 >= -1){
            tempCol.add_index(m);
            if(edges[m].edgeInfo1 >= 0){
                tempCol.add_index(edges[m].edgeInfo1);
            }
            if(edges[m].edgeInfo2 >= 0){
                tempCol.add_index(edges[m].edgeInfo2);
            }
            thresh = std::max(thresh, edges[m].deathTime());
            continue;
        }
        // add column of m normally
        if(edges[m].edgeInfo1 == -2){
            tempCol.add_index(m);
            tempCol.add_col(COLM(edges[m]));
            thresh = std::max(thresh, edges[m].deathTime());
            continue;
        }
        tempCol.clear();
        return INFINITY;
    }
    tempCol.clear();
    return thresh;
}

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

// Skipping cofaces: since the boundary of the boundary of abcd is zero, the boundary of abd is the sum of
// the boundaries of abc, acd and bcd. If those three triangles all have strictly lower grade than abd,
// then removing abd from the filtration does not change the space of boundaries at any grade, so the H1
// barcode is unchanged, and abd does not need to be reduced. (Strictly lower grade makes the removals
// well-founded: a skipped triangle is never needed to justify skipping a triangle of lower or equal grade.)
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

// The spanning tree of H0 deaths, rooted at point 0: the parent and the depth of each point.
std::vector<int32_t> treeParent, treeDepth;

void rootTree(const std::vector<std::vector<int32_t>>& treeNbors){
    treeParent.assign(noOfPoints, -1);
    treeDepth.assign(noOfPoints, 0);
    std::vector<int32_t> queue;
    queue.reserve(noOfPoints);
    queue.push_back(0);
    treeParent[0] = 0;
    for(size_t h = 0; h < queue.size(); h++){
        const int32_t x = queue[h];
        for(int32_t y : treeNbors[x]){
            if(treeParent[y] < 0){
                treeParent[y] = x;
                treeDepth[y] = treeDepth[x] + 1;
                queue.push_back(y);
            }
        }
    }
}

// Calls f(m) for each interior vertex m of the path from p to q in the tree, until f returns true. Walks up from
// the deeper of the two current ends, so every vertex visited is on the path.
template<class F> inline void forEachPathVertex(int32_t p, int32_t q, F f){
    int32_t x = p, y = q;
    while(true){
        int32_t m;
        if(treeDepth[x] >= treeDepth[y]){ x = treeParent[x]; m = x; }
        else{ y = treeParent[y]; m = y; }
        // m is p or q: no interior vertices left. x == y: the two ends met at their common ancestor, visited already.
        if(m == p || m == q || x == y) return;
        if(f(m)) return;
    }
}

std::vector<std::pair<double, double>> H1barcode(){
    std::vector<std::pair<phat::index, phat::index>> columnsH0(noOfPoints, std::pair{-1, -1});
    std::vector<std::vector<int32_t>> treeNbors(noOfPoints);   // the spanning tree of H0 deaths
    for(phat::index k=0; k < noOfPairs; k++){
        edge& edg = edges[k];
        const auto [p, q] = edg.points;
        if(!edg.computemu(p,q)){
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
                treeNbors[p].push_back(q);
                treeNbors[q].push_back(p);
                break;
            }
        }
    }
    rootTree(treeNbors);
    std::vector<std::vector<int32_t>>().swap(treeNbors);
    /////////////////////////////////////
    ////         Computing H1        ////
    /////////////////////////////////////
    column zeroColumn = {};
    std::vector<std::pair<double, double>> barcode(H1pivotcounter);
    bit_tree_column bitColumnSingleEdge, bitColumnpqr;
    bitColumnSingleEdge.init(noOfPairs);
    bitColumnpqr.init(noOfPairs);
    // Before the main loop: for each edge ab that creates an H1 class, reduce one triangle abc, where c is on the path
    // from a to b in the spanning tree and abc has no obtuse angle; of those, the one of lowest grade. This gives almost
    // every such edge a finite death time early, an upper bound that the main loop lowers to the right value. Then
    // threshForZeroingOut() is finite for far more edges, so fewer triangles pass the checks in the coface loops below.
    // This is safe: reduceUnc() handles triangles in any order (the main loop does not take them in order of grade
    // either), and reducing an extra triangle of the filtration does not change the barcode.
    // Such a c exists: since ab is uncrowded, the angle at c is never obtuse. Let t(c) be the position of the
    // projection of c onto the line ab, with t(a) = 0 and t(b) = 1; the angle at a (at b) is obtuse iff t(c) < 0 (> 1).
    // If no interior vertex of the path had 0 <= t(c) <= 1, some edge of the path would go from t <= 0 to t >= 1 with
    // an end strictly outside [0, 1], and would be longer than ab. But the path edges came before ab in the H0 loop.
    // (If rounding rejects every c, the edge is skipped; that only means less is gained.)
    for(phat::index s = 0; s < H1pivotcounter; s++){
        const phat::index k = slotEdge[s];
        const phat::index aIndex = edges[k].points.first;
        const phat::index bIndex = edges[k].points.second;
        const double ab = edges[k].distance();
        int32_t best = -1;
        double bestGrade = INFINITY;
        forEachPathVertex((int32_t)aIndex, (int32_t)bIndex, [&](int32_t c){
            const double ac = sqDist(aIndex, c), bc = sqDist(bIndex, c);
            if(obtuse(ab, ac, bc) || obtuse(ab, bc, ac) || obtuse(ac, bc, ab)) return false;
            const double g = circumDiamSq(ab, ac, bc);   // computed as in the main loop, so the grades agree
            if(g < bestGrade){
                bestGrade = g;
                best = c;
            }
            return false;
        });
        if(best < 0) continue;
        bitColumnpqr.add_index(k);
        bitColumnpqr.add_index(edgeIndices[pairIndex(aIndex, best)]);
        bitColumnpqr.add_index(edgeIndices[pairIndex(bIndex, best)]);
        reduceUnc(&bitColumnpqr, bestGrade, false);
    }
    struct Cand { int32_t c; double g, pc, qc; };   // c, grade of pqc, |pc|^2, |qc|^2
    std::vector<Cand> zeroCofaces;   // candidates c: cofaces pqc of the current edge pq that reduced to zero
    phat::index i = -1;
    for(edge& edg : edges){
        i++;
        double pq = edg.distance();
        bitColumnSingleEdge.add_index(i);
        if(reduceUnc(&bitColumnSingleEdge, pq, true)){
            edg.edgeInfo1 = -1;
            edg.edgeInfo2 = -1;
            continue;
        }
        const phat::index pIndex = edg.points.first;
        const phat::index qIndex = edg.points.second;
        column columnSingleEdge = {};
        bitColumnSingleEdge.get_col_and_clear(columnSingleEdge);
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
            ////////////////////////////////////////////////////////////////
            ////  A bunch of checks that may allow skipping iterations  ////
            ////////////////////////////////////////////////////////////////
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
            // bitColumnpqr is empty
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
            bitColumnpqr.add_index(prIndex);
            bitColumnpqr.add_index(qrIndex);
            bitColumnpqr.add_col(columnSingleEdge);
            const bool changedSomething = reduceUnc(&bitColumnpqr, pqrDiameter, false);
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

int main(int argc, char** argv) {
    std::string input_filename, output_filename;
    parse_command_line(argc, argv, input_filename, output_filename);
    if(!load_ascii(input_filename, pointCloud, dim)){
        return 1;
    }
    if(pointCloud.size() < 2 || pointCloud.size() > 65536){
        std::cerr << "Error: need between 2 and 65536 points, got " << pointCloud.size() << "\n";
        return 1;
    }
    noOfPoints = (int32_t)pointCloud.size();
    noOfPairs = (phat::index)noOfPoints*(noOfPoints-1)/2;
    tempCol.init(noOfPairs);
    exhCol.init(noOfPairs);
    // Timing goes to std::cerr, so that standard output contains only the barcode.
    std::cerr << noOfPoints << " points in dimension " << dim << "\n";
    coords.resize((size_t)noOfPoints*dim);
    for(int a=0; a<noOfPoints; a++) for(int l=0; l<dim; l++) coords[(size_t)a*dim+l] = pointCloud[a][l];
    auto start = std::chrono::steady_clock::now();
    // The distance matrix takes 8 bytes per ordered pair, so it is used for up to about 13,700 points.
    if(dim >= 16 && (double)noOfPoints*noOfPoints*sizeof(double) <= 1.5e9){
        distMatrix.resize((size_t)noOfPoints*noOfPoints);
        #pragma omp parallel for schedule(dynamic, 16)
        for(phat::index a = 0; a < noOfPoints; a++)
            for(phat::index b = 0; b < noOfPoints; b++) distMatrix[a*noOfPoints + b] = a == b ? 0.0 : sqDistCoords(a, b);
        distStride = noOfPoints;
    }
    allSortedDistances();
    nborsSortedByDist = sortedDistancesFromEachPoint();
    auto end = std::chrono::steady_clock::now();
    std::chrono::duration<double> firstTime = end - start;
    std::cerr << "Time for distances: " << firstTime.count() << " seconds\n";
    auto start2 = std::chrono::steady_clock::now();
    std::vector<std::pair<double, double>> barcode = H1barcode();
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