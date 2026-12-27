// velocech_all_degrees: Čech persistent homology of a point cloud in R^d in all degrees 0..maxdim,
// following Algorithm 3 of "Veločech: Fast computation of Čech persistent homology in high dimension".
//
// Degrees 0 and 1 run the code of velocech.cpp, extended in one way: for every H1 class that dies it records the
// triangle that kills it (the label of the column, swapped along with the column in out-of-order reductions).
// Those triangles are the uncrowded 2-simplices that are paired with an edge, which degree 2 needs for Line 5 of
// Algorithm 3 (compress principle). Degrees >= 2 use a general implementation of the same algorithm for k-simplices
// (class GenericDegree), with the optimizations of velocech.cpp that carry over to higher degrees.
//
// Usage: velocech_all_degrees <input_file> [output_file] [--maxdim K] [--generic-h1]
// Output: one bar per line, 'degree birth death', as squared Čech diameters (like velocech.cpp).

#include <iostream>
#include <vector>
#include <chrono>
#include <utility>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstring>
#include <string>
#include <deque>
#include "phat_helper_functions.h"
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
const double obtuseMargin = 1e-10;
const double diamMargin = 1e-10;   // relative; see obtuseMargin
inline bool obtuse(double a, double b, double c){ return a + b < c*(1 - obtuseMargin); }

std::vector<std::vector<double>> pointCloud;
std::vector<std::vector<uint16_t>> nborsSortedByDist;    // for each point p, the other points sorted by distance to p
std::vector<int32_t> edgeIndices;                          // edgeIndices[pairIndex(a, b)] = position of edge ab in edges

int dim;
int32_t noOfPoints;
phat::index noOfPairs;
std::vector<double> coords;  // flat copy of pointCloud: point a is coords[a*dim .. a*dim+dim-1]
std::vector<double> distMat; // all squared distances, if noOfPoints <= maxPointsForDistMatrix (higher degrees need many)
const int32_t maxPointsForDistMatrix = 4096;
// For dim >= 8: four independent partial sums, so consecutive additions do not have to wait for each other.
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
inline double sqDistCompute(phat::index a, phat::index b){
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
// Symmetric bit for bit: (x-y)^2 == (y-x)^2 in floating point.
inline double sqDist(phat::index a, phat::index b){
    if(!distMat.empty()) return distMat[a*noOfPoints + b];
    return sqDistCompute(a, b);
}

// position of the pair {a, b} (a != b) in the list of all pairs i<j, ordered by i and then j
inline phat::index pairIndex(phat::index a, phat::index b){
    if(a > b) std::swap(a, b);
    return a*noOfPoints - a*(a+1)/2 + (b - a - 1);
}

//////////////////////////////////////////////////////////////////////////////////////
////  Simplices as 128-bit codes: the sorted vertices, 16 bits each (v[0] lowest)  ////
//////////////////////////////////////////////////////////////////////////////////////
using Code = unsigned __int128;
constexpr int MAXV = 8;   // simplices with up to 8 vertices: rows of degree <= 6 and their cofacets
constexpr int MAXDEGREE = MAXV - 2;
inline Code packSorted(const int* v, int m){
    Code c = 0;
    for(int i = 0; i < m; i++) c |= (Code)(uint16_t)v[i] << (16*i);
    return c;
}
inline void unpackCode(Code c, int m, int* v){
    for(int i = 0; i < m; i++) v[i] = (int)(uint16_t)(c >> (16*i));
}
inline Code triCode(int a, int b, int c){
    int v[3] = {a, b, c};
    std::sort(v, v + 3);
    return packSorted(v, 3);
}

bit_tree_column tempCol;
phat::index H1pivotcounter = 0;

std::vector<edge> edges;
// Death times are only stored for edges that can die: the uncrowded edges that create an H1 class.
// All other edges (crowded, or killed in H0) have death time -1.
std::vector<double> deathTimes;
std::vector<Code> killerOfSlot;            // for each slot, the triangle whose column has the edge as pivot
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
                if(obtuse(sqDist(pIndex, m), sqDist(m, qIndex), distance)) {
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
// Rewrites col so that none of its entries can be expanded at time d (exhaustive reduction).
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

// Reduces bitCol at time deathT (velocech.cpp's reduceUnc). label is the triangle whose boundary bitCol started as;
// it is stored as the killer of the edge that gets a new pivot, and swapped along with the columns in a swap.
bool reduceUnc(bit_tree_column* bitCol, double& deathT, bool doNotTouchOtherColumns, Code& label){
    bool returnVal = false;
    while(!bitCol->is_empty()){
        phat::index m = bitCol->get_max_index();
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
            killerOfSlot[edges[m].slot] = label;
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
            std::swap(killerOfSlot[edges[m].slot], label);
            column tempcol;
            bitCol->get_col(tempcol);
            exhaust(tempcol, edges[m].deathTime());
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
                if(!hadCol){
                    edges[m].edgeInfo2 = (int32_t)cols.size();
                    cols.emplace_back();
                }
                edges[m].edgeInfo1 = -2;
                std::swap(COLM(edges[m]), tempcol);
            }
            else{
                if(hadCol){
                    column().swap(COLM(edges[m]));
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

// Squared circumdiameter of a triangle with squared side lengths x, y, z (see velocech.cpp for the numerics).
inline double circumDiamSq(double x, double y, double z){
    const double lo = std::min(x, y), hi = std::max(x, y);
    const double a = std::min(lo, z);
    const double c = std::max(hi, z);
    const double b = std::max(lo, std::min(hi, z));
    const double t = (b - c) + a;
    return std::max(c, 2*a*b*c/(2*a*b - t*t/2));
}

// Squared diameter of the minimal enclosing ball of a triangle with squared side lengths x, y, z.
inline double triGrade(double x, double y, double z){
    const double m = std::max(x, std::max(y, z));
    if(2*m >= x + y + z) return m;
    return circumDiamSq(x, y, z);
}

const double skipMargin = 1 - 1e-12;
long long noOfSkipped = 0, noOfReduced = 0;

inline void setSortKey(edge& e, double d){
    uint64_t b; std::memcpy(&b, &d, sizeof(double));
    e.edgeInfo1 = (int32_t)(uint32_t)b;
    e.edgeInfo2 = (int32_t)(uint32_t)(b >> 32);
}
inline double sortKey(const edge& e){
    const uint64_t b = (uint64_t)(uint32_t)e.edgeInfo1 | ((uint64_t)(uint32_t)e.edgeInfo2 << 32);
    double d; std::memcpy(&d, &b, sizeof(double)); return d;
}

void allSortedDistances() {
    edges.resize(noOfPairs);
    #pragma omp parallel for schedule(dynamic, 16)
    for (phat::index i=0; i < noOfPoints; i++){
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

// Degree 0 (velocech.cpp's H0 loop). Also computes mu for every edge, which degree 1 needs.
// h0Deaths: the squared lengths of the edges that kill an H0 class. negativeEdges: the codes of those edges.
void H0(std::vector<double>& h0Deaths, std::vector<Code>& negativeEdges){
    std::vector<std::pair<phat::index, phat::index>> columnsH0(noOfPoints, std::pair{-1, -1});
    for(phat::index k=0; k < noOfPairs; k++){
        edge& edg = edges[k];
        const auto [p, q] = edg.points;
        if(!edg.computemu(p,q)){
            continue;
        }
        int pivot = q;
        int nonpivot = p;
        while(true){
            if(columnsH0[pivot].second != -1){
                int otherNonpivot = columnsH0[pivot].first;
                if(nonpivot == otherNonpivot){
                    H1pivotcounter++;
                    edg.slot = (int32_t)deathTimes.size();
                    deathTimes.push_back(-1);
                    killerOfSlot.push_back(0);
                    slotEdge.push_back((int32_t)k);
                    break;
                }
                pivot = std::max(nonpivot, otherNonpivot);
                nonpivot = std::min(nonpivot, otherNonpivot);
            }
            else{
                columnsH0[pivot] = {nonpivot, pivot};
                edg.edgeInfo1 = -1;
                edg.edgeInfo2 = -1;
                h0Deaths.push_back(edg.distance());
                const int v[2] = {(int)p, (int)q};
                negativeEdges.push_back(packSorted(v, 2));
                break;
            }
        }
    }
}

// Degree 1: velocech.cpp's H1 loop. killers: the triangles that kill the H1 classes (the 2-simplices paired with an edge).
std::vector<std::pair<double, double>> H1velocech(std::vector<Code>& killers){
    std::vector<std::pair<double, double>> barcode(H1pivotcounter);
    bit_tree_column bitColumnSingleEdge, bitColumnpqr;
    bitColumnSingleEdge.init(noOfPairs);
    bitColumnpqr.init(noOfPairs);
    struct Cand { int32_t c; double g, pc, qc; };
    std::vector<Cand> zeroCofaces;
    phat::index i = -1;
    for(edge& edg : edges){
        i++;
        double pq = edg.distance();
        bitColumnSingleEdge.add_index(i);
        Code noLabel = 0;
        if(reduceUnc(&bitColumnSingleEdge, pq, true, noLabel)){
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
        const std::vector<uint16_t>& nborsP = nborsSortedByDist[pIndex];
        for(phat::index j=0; j < (phat::index)nborsP.size(); j++){
            const phat::index rIndex = nborsP[j];
            if(rIndex == qIndex){
                continue;
            }
            const double pr = sqDist(pIndex, rIndex);
            const double qr = sqDist(qIndex, rIndex);
            if(obtuse(pq, pr, qr) || obtuse(pq, qr, pr)){
                continue;
            }
            double pqrDiameter = circumDiamSq(pq, pr, qr);
            if(obtuse(pr, qr, pq)){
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
            Code label = triCode((int)pIndex, (int)qIndex, (int)rIndex);
            const bool changedSomething = reduceUnc(&bitColumnpqr, pqrDiameter, false, label);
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
    for(phat::index s=0; s < H1pivotcounter; s++){
        barcode[s] = {edges[slotEdge[s]].distance(), deathTimes[s]};
        if(deathTimes[s] >= 0) killers.push_back(killerOfSlot[s]);
    }
    return barcode;
}

///////////////////////////////////////////////////////////////////////////////////
////                     Degrees >= 2 (and optionally 1)                       ////
///////////////////////////////////////////////////////////////////////////////////

inline uint64_t hashCode(Code c){
    uint64_t x = (uint64_t)c ^ ((uint64_t)(c >> 64) * 0x9E3779B97F4A7C15ULL);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return x;
}

// Open addressing hash map with Code keys (linear probing). The key with all bits set is never a simplex.
template<class V>
class FlatMap {
    std::vector<Code> keys;
    std::vector<V> vals;
    size_t mask = 0, count = 0;
    static constexpr Code EMPTY = ~(Code)0;
    void rehash(size_t cap){
        std::vector<Code> oldKeys; std::vector<V> oldVals;
        oldKeys.swap(keys); oldVals.swap(vals);
        keys.assign(cap, EMPTY); vals.assign(cap, V());
        mask = cap - 1; count = 0;
        for(size_t i = 0; i < oldKeys.size(); i++) if(oldKeys[i] != EMPTY) insert(oldKeys[i], oldVals[i]);
    }
public:
    FlatMap(){ rehash(1024); }
    size_t size() const { return count; }
    void clear(){ std::fill(keys.begin(), keys.end(), EMPTY); count = 0; }
    V* find(Code k){
        size_t i = hashCode(k) & mask;
        while(true){
            if(keys[i] == k) return &vals[i];
            if(keys[i] == EMPTY) return nullptr;
            i = (i + 1) & mask;
        }
    }
    bool contains(Code k){ return find(k) != nullptr; }
    void insert(Code k, const V& v){
        if(2*(count + 1) > keys.size()) rehash(2*keys.size());
        size_t i = hashCode(k) & mask;
        while(keys[i] != EMPTY && keys[i] != k) i = (i + 1) & mask;
        if(keys[i] == EMPTY){ keys[i] = k; count++; }
        vals[i] = v;
    }
    // Backward-shift deletion: moves later entries of the probe sequence into the hole, so no tombstones are needed.
    void erase(Code k){
        size_t i = hashCode(k) & mask;
        while(keys[i] != k){
            if(keys[i] == EMPTY) return;
            i = (i + 1) & mask;
        }
        size_t hole = i;
        for(size_t j = (i + 1) & mask; keys[j] != EMPTY; j = (j + 1) & mask){
            const size_t home = hashCode(keys[j]) & mask;
            // keys[j] may move into the hole iff its home position is not cyclically in (hole, j]
            if(((j - home) & mask) >= ((j - hole) & mask)){
                keys[hole] = keys[j]; vals[hole] = vals[j];
                hole = j;
            }
        }
        keys[hole] = EMPTY;
        count--;
    }
};

// A ball given by its support: the points s[0..m-1] (sorted) lie on its boundary, and its center is
// sum lam[i]*s[i] with sum lam[i] = 1. grade is the squared diameter (4*R2), the unit used everywhere.
struct Ball {
    int m;
    int s[MAXV];
    double lam[MAXV];
    double R2, grade;
    bool degenerate;   // the points are (numerically) affinely dependent: no unique circumscribed ball
};
const double lamEps = 1e-9;          // a simplex whose circumcenter has all barycentric coordinates > lamEps is not self-crowded
long long nonGenericEvents = 0;      // situations that cannot occur for points in general position

// The circumscribed ball of the sorted points v[0..m-1]: center in their affine hull, all of them on the boundary
// (the "Gabriel ball"). Computed from the squared distances only, and canonically: the result depends only on the
// vertex set, so a simplex gets bit-identical grades wherever it is computed.
void circumBall(const int* v, int m, Ball& b){
    b.m = m; b.degenerate = false;
    for(int i = 0; i < m; i++) b.s[i] = v[i];
    if(m == 1){ b.lam[0] = 1; b.R2 = 0; b.grade = 0; return; }
    if(m == 2){ b.lam[0] = b.lam[1] = 0.5; b.grade = sqDist(v[0], v[1]); b.R2 = b.grade/4; return; }
    if(m == 3){
        const double A = sqDist(v[1], v[2]), B = sqDist(v[0], v[2]), C = sqDist(v[0], v[1]);
        const double w0 = A*(B + C - A), w1 = B*(A + C - B), w2 = C*(A + B - C);
        const double S = w0 + w1 + w2;   // 16 * area^2
        const double mx = std::max(A, std::max(B, C));
        if(!(S > 1e-12*mx*mx)){
            b.degenerate = true;
            b.lam[0] = b.lam[1] = b.lam[2] = 1.0/3; b.grade = mx; b.R2 = mx/4;
            return;
        }
        b.lam[0] = w0/S; b.lam[1] = w1/S; b.lam[2] = w2/S;
        b.grade = circumDiamSq(A, B, C);   // same function and argument order as velocech.cpp
        b.R2 = b.grade/4;
        return;
    }
    // Gram matrix of the vectors v[i]-v[0], i >= 1. The center is v[0] + sum_i x_i (v[i]-v[0]) with G x = diag(G)/2.
    const int r = m - 1;
    double d0[MAXV], G[MAXV][MAXV], L[MAXV][MAXV], y[MAXV], x[MAXV];
    double mx = 0, maxDiag = 0;
    for(int i = 1; i < m; i++){ d0[i] = sqDist(v[0], v[i]); maxDiag = std::max(maxDiag, d0[i]); }
    for(int i = 1; i < m; i++){
        G[i-1][i-1] = d0[i];
        for(int j = 1; j < i; j++){
            const double dij = sqDist(v[i], v[j]);
            mx = std::max(mx, dij);
            G[i-1][j-1] = G[j-1][i-1] = (d0[i] + d0[j] - dij)/2;
        }
    }
    mx = std::max(mx, maxDiag);
    for(int i = 0; i < r; i++){
        for(int j = 0; j <= i; j++){
            double s = G[i][j];
            for(int l = 0; l < j; l++) s -= L[i][l]*L[j][l];
            if(i == j){
                if(!(s > 1e-12*maxDiag)){
                    b.degenerate = true;
                    for(int t = 0; t < m; t++) b.lam[t] = 1.0/m;
                    b.grade = mx; b.R2 = mx/4;
                    return;
                }
                L[i][i] = std::sqrt(s);
            }
            else L[i][j] = s/L[j][j];
        }
    }
    for(int i = 0; i < r; i++){
        double s = d0[i+1]/2;
        for(int l = 0; l < i; l++) s -= L[i][l]*y[l];
        y[i] = s/L[i][i];
    }
    for(int i = r - 1; i >= 0; i--){
        double s = y[i];
        for(int l = i + 1; l < r; l++) s -= L[l][i]*x[l];
        x[i] = s/L[i][i];
    }
    double sum = 0, R2 = 0;
    for(int i = 0; i < r; i++){ b.lam[i+1] = x[i]; sum += x[i]; R2 += x[i]*d0[i+1]; }
    b.lam[0] = 1 - sum;
    b.R2 = R2/2;
    b.grade = std::max(4*b.R2, mx);   // never below the longest edge (rounding)
}

// True iff point x is clearly inside the ball b (same margin and semantics as obtuse(); for a ball with two support
// points it is exactly velocech.cpp's test, so mu of an edge is the same as computemu's).
// Uses |x - c|^2 = sum_i lam_i |x - s_i|^2 - R^2, which holds for any affine combination c = sum lam_i s_i of
// points s_i at distance R from c.
inline bool insideClearly(const Ball& b, int x){
    if(b.m <= 1) return false;
    if(b.m == 2) return obtuse(sqDist(b.s[0], x), sqDist(x, b.s[1]), b.grade);
    if(b.degenerate) return false;
    double s = 0;
    for(int i = 0; i < b.m; i++) s += b.lam[i]*sqDist(x, b.s[i]);
    return s < 2*b.R2*(1 - obtuseMargin);
}

// Minimal enclosing ball of the sorted points v[0..m-1], as the circumscribed ball of its support sigma_B.
// A simplex is self-crowded iff some vertex is clearly inside the MEB of the other vertices, and then that MEB is
// also the MEB of the simplex. Otherwise the MEB is the circumscribed ball (its center has positive barycentric
// coordinates; this is the fast path for >= 4 points). For triangles this is exactly velocech.cpp's convention:
// self-crowded iff clearly obtuse, and otherwise graded by circumDiamSq.
void meb(const int* v, int m, Ball& out){
    if(m <= 2){ circumBall(v, m, out); return; }
    if(m >= 4){
        circumBall(v, m, out);
        if(!out.degenerate){
            double mn = out.lam[0];
            for(int i = 1; i < m; i++) mn = std::min(mn, out.lam[i]);
            if(mn > lamEps) return;
        }
    }
    int w[MAXV];
    Ball sub, best;
    best.grade = -1;
    for(int i = 0; i < m; i++){
        int c = 0;
        for(int j = 0; j < m; j++) if(j != i) w[c++] = v[j];
        meb(w, m - 1, sub);
        if(insideClearly(sub, v[i])){ out = sub; return; }
        if(sub.grade > best.grade) best = sub;
    }
    if(m == 3){ circumBall(v, 3, out); return; }
    if(out.degenerate){
        // affinely dependent, but no vertex clearly inside the MEB of the others (e.g. four cocircular points)
        nonGenericEvents++;
        out = best;
    }
}

inline double mebGrade(int* v, int m){
    std::sort(v, v + m);
    Ball b;
    meb(v, m, b);
    return b.grade;
}

// v (sorted, m entries) plus c (not in v), sorted, into out; returns the position of c in out.
inline int insertSorted(const int* v, int m, int c, int* out){
    int j = 0, pos = -1;
    for(int i = 0; i < m; i++){
        if(pos < 0 && c < v[i]){ pos = j; out[j++] = c; }
        out[j++] = v[i];
    }
    if(pos < 0){ pos = j; out[j++] = c; }
    return pos;
}

enum Kind : uint8_t { UNCROWDED = 0, CROWDED_UP = 1, ZERO = 2 };
// Classification of a k-simplex sigma with MEB B (Lemma 3.4, Algorithm 1):
//   ZERO:       paired with a (k-1)-simplex: mu(sigma) is in sigma (then sigma = (sigma \ mu) ∪ mu, Line 8 of the
//               previous degree), or sigma is uncrowded and killed a class of degree k-1 (compress principle, Line 6)
//   CROWDED_UP: mu(sigma) is not in sigma, so sigma is paired with sigma ∪ mu (Line 8): sigma can be replaced by
//               the sum of the other facets of sigma ∪ mu. Those facets that still contain sigma_B also have MEB B
//               and contain mu, so they are ZERO. What remains is the sum over v in sigma_B of sigma ∪ {mu} \ {v},
//               all of strictly lower grade.
//   UNCROWDED:  a row of the reduction; it creates a class of degree k.
// mu(B) is the first point in the neighbour list of the smallest vertex of sigma_B that is clearly inside B and not
// in sigma_B. It depends only on B, as Algorithm 1 requires, and for edges it is velocech.cpp's computemu.
struct ClassInfo { double grade; int32_t mu; uint8_t kind; uint8_t supMask; };

class GenericDegree {
public:
    const int k, m;   // the rows are the k-simplices, with m = k+1 vertices
    long long nRows = 0, nLoops = 0, nReduced = 0, nSkipped = 0, nKillersCrowded = 0;
    GenericDegree(int k_, const std::vector<Code>& negativeSimplices) : k(k_), m(k_ + 1){
        if(k < 1 || k > MAXDEGREE){ std::cerr << "GenericDegree: degree out of range\n"; std::exit(1); }
        for(Code c : negativeSimplices) negative.insert(c, 1);
    }

    // Line 11: every k-simplex rho, grouped by its longest edge (in the sorted order of edges), so roughly by grade.
    void run(){
        std::vector<int> W;
        int chosen[MAXV];
        posInW.assign(noOfPoints, -1);
        for(phat::index e = 0; e < noOfPairs; e++){
            curEdge = e;
            const int p = edges[e].points.first, q = edges[e].points.second;
            curP = p; curQ = q;
            if(k == 1){
                const int v[2] = {p, q};
                processRow(v, packSorted(v, 2));
                continue;
            }
            // the points y with py and qy both before pq
            W.clear();
            for(uint16_t y : nborsSortedByDist[p]){
                if(y == q) break;
                if(edgeIndices[pairIndex(q, y)] < e) W.push_back(y);
            }
            for(int i = 0; i < (int)W.size(); i++) posInW[W[i]] = i;
            if((int)W.size() >= k - 1) enumerate(W, 0, 0, chosen, p, q);
            for(int y : W) posInW[y] = -1;
        }
    }

    // positive-length bars (birth, death), death INFINITY for a class that never died
    std::vector<std::pair<double, double>> bars() const {
        std::vector<std::pair<double, double>> out;
        for(const Row& r : rows) if(r.death > r.birth) out.push_back({r.birth, r.death});
        return out;
    }
    // the (k+1)-simplices that kill a class: they are zero rows in degree k+1
    std::vector<Code> killers() const {
        std::vector<Code> out;
        for(const Row& r : rows) if(r.death < INFINITY) out.push_back(r.killer);
        return out;
    }
    size_t noOfRows() const { return rows.size(); }

private:
    FlatMap<uint8_t> negative;          // uncrowded k-simplices paired with a (k-1)-simplex (the killers of degree k-1)
    FlatMap<uint8_t> nonzeroAtBirth;    // processed rows that were not zero at their grade (Line 12)
    FlatMap<uint8_t> notExpandable;     // CROWDED_UP simplices treated as rows (see expandCrowded)
    FlatMap<ClassInfo> cache;           // classification of k-simplices met as entries of columns
    const size_t cacheLimit = (size_t)1 << 21;
    FlatMap<int32_t> rowIdOf;           // uncrowded rows that have been seen
    struct Row { Code code; double birth; uint8_t sup; double death; Code killer; std::vector<int32_t> col; };
    // For a dead row: its column (sum of the boundary of the killer and earlier columns), without the pivot,
    // exhaustively reduced at the death time: only rows that are alive or die later. death INFINITY: alive.
    std::vector<Row> rows;
    phat::index curEdge = 0;                  // position of the longest edge of the rows being processed
    int curP = -1, curQ = -1;           // that edge
    // The rows of a batch are pq ∪ (a (k-1)-subset of W), enumerated in lexicographic order of the positions in W
    // of the subset. posInW: position in W (-1 if not in W); curPos: the positions for the current row.
    std::vector<int> posInW;
    int curPos[MAXV];

    // Heap entry: a k-simplex c, its grade g and the size s of the support sigma_B of its MEB. The order of the rows
    // (any total order refining the grade works) is by (g, s, c); the pivot is the max. Ties of g between different
    // balls do not happen for points in general position, but rounding creates them near degenerate positions
    // (e.g. a nearly right triangle gets exactly the grade of its longest edge). Ordering by s there keeps the terms
    // of a crowded expansion (which lose a support point) smaller than the simplex they replace.
    struct HE { double g; uint8_t s; Code c; };
    static bool heLess(const HE& a, const HE& b){
        return a.g < b.g || (a.g == b.g && (a.s < b.s || (a.s == b.s && a.c < b.c)));
    }
    static uint8_t supSize(const ClassInfo& ci){ return (uint8_t)__builtin_popcount(ci.supMask); }
    std::vector<HE> work, colRho, scratch;
    FlatMap<uint8_t> zeroEarly;         // simplices not yet processed as rows that are zero at their grade
    const size_t zeroEarlyLimit = (size_t)1 << 22;
    // Simplices for which zeroAtOwnGrade said no, with the value of deathVersion at that moment. The answer can
    // only change when some row gets a new death time (that is what deathVersion counts), so until then the
    // simplex is just kept in columns without evaluating it again. (Keeping it is always correct.)
    FlatMap<uint32_t> notZeroEarly;
    uint32_t deathVersion = 0;
    std::deque<std::vector<HE>> heapPool;   // one column per level of zeroAtOwnGrade (deque: stable references)
    int evalDepth = 0;
    static constexpr int maxEvalDepth = 64;
    struct Cand { int c; double g; };
    std::vector<Cand> cands;

    // Removes and returns the max entry of a column stored as a heap, after cancelling pairs (mod 2).
    static bool popPivot(std::vector<HE>& h, HE& out){
        while(!h.empty()){
            std::pop_heap(h.begin(), h.end(), heLess);
            out = h.back(); h.pop_back();
            if(!h.empty() && h.front().c == out.c){
                std::pop_heap(h.begin(), h.end(), heLess);
                h.pop_back();
                continue;
            }
            return true;
        }
        return false;
    }
    static void pushHeap(std::vector<HE>& h, const HE& e){ h.push_back(e); std::push_heap(h.begin(), h.end(), heLess); }

    // rows have 2..MAXV-1 vertices (checked in the constructor); lets the compiler bound the local arrays
    void assumeM() const { if(m < 2 || m > MAXV - 1) __builtin_unreachable(); }
    phat::index longestEdgePos(const int* v) const {
        assumeM();
        phat::index best = -1;
        for(int i = 0; i < m; i++) for(int j = i + 1; j < m; j++)
            best = std::max<phat::index>(best, edgeIndices[pairIndex(v[i], v[j])]);
        return best;
    }
    // Rows are processed in batches by longest edge, and within a batch in the order of enumerate.
    // Returns -1 if the row c has been processed, 1 if it will be processed later, 0 if it is the current row.
    int processedState(Code c){
        assumeM();
        int v[MAXV];
        unpackCode(c, m, v);
        const phat::index l = longestEdgePos(v);
        if(l != curEdge) return l < curEdge ? -1 : 1;
        int pos[MAXV], n2 = 0;
        for(int i = 0; i < m; i++){
            if(v[i] == curP || v[i] == curQ) continue;
            int ps = posInW[v[i]];
            if(ps < 0) return 0;   // cannot happen (all edges of c are before pq); keeping c is always correct
            int j = n2++;
            for(; j > 0 && pos[j-1] > ps; j--) pos[j] = pos[j-1];
            pos[j] = ps;
        }
        for(int i = 0; i < n2; i++) if(pos[i] != curPos[i]) return pos[i] < curPos[i] ? -1 : 1;
        return 0;
    }

    ClassInfo classify(const int* v, Code code){
        assumeM();
        Ball b;
        meb(v, m, b);
        ClassInfo ci;
        ci.grade = b.grade; ci.mu = -1; ci.supMask = 0;
        for(int i = 0; i < m; i++) for(int j = 0; j < b.m; j++) if(v[i] == b.s[j]) ci.supMask |= (uint8_t)(1 << i);
        const int a = b.s[0];
        if(b.m >= 2){
            for(uint16_t y : nborsSortedByDist[a]){
                if(sqDist(a, y) > b.grade) break;   // a point clearly inside B is closer to a than the diameter
                bool inSupport = false;
                for(int j = 0; j < b.m; j++) if(b.s[j] == y) inSupport = true;
                if(inSupport) continue;
                if(insideClearly(b, y)){ ci.mu = y; break; }
            }
        }
        if(ci.mu < 0){
            if(b.m < m) nonGenericEvents++;   // self-crowded, but no vertex clearly inside: cannot happen generically
            ci.kind = negative.contains(code) ? ZERO : UNCROWDED;
        }
        else{
            bool muIn = false;
            for(int i = 0; i < m; i++) if(v[i] == ci.mu) muIn = true;
            ci.kind = muIn ? ZERO : CROWDED_UP;
            if(ci.kind == CROWDED_UP && notExpandable.contains(code)) ci.kind = UNCROWDED;
            if(negative.contains(code)) nKillersCrowded++;   // a killer of degree k-1 should be uncrowded
        }
        return ci;
    }
    ClassInfo info(Code c){
        assumeM();
        if(ClassInfo* p = cache.find(c)) return *p;
        int v[MAXV];
        unpackCode(c, m, v);
        const ClassInfo ci = classify(v, c);
        if(cache.size() >= cacheLimit) cache.clear();
        cache.insert(c, ci);
        return ci;
    }
    // Is the k-simplex t, not yet processed as a row, zero at its own grade (the test of Line 12)? Being zero at some
    // time is permanent, so a positive answer is remembered in zeroEarly: the column entries that reach t drop it
    // directly instead of expanding it again, and processRow skips t. Recursive (t's own expansion may meet other
    // unprocessed simplices); beyond maxEvalDepth, t is just kept in the column, which is always correct.
    bool zeroAtOwnGrade(Code t, const ClassInfo& ti){
        if(ti.kind != CROWDED_UP) return false;   // an uncrowded row creates a class
        if(evalDepth >= maxEvalDepth) return false;
        if(const uint32_t* p = notZeroEarly.find(t); p && *p == deathVersion) return false;
        if(evalDepth == (int)heapPool.size()) heapPool.emplace_back();
        std::vector<HE>& h = heapPool[evalDepth++];
        h.clear();
        if(!expandCrowded(h, t, ti)){ evalDepth--; return false; }   // t is now treated as a row
        double g = ti.grade;
        Code noLabel = 0;
        const bool z = reduce(h, g, noLabel, true);
        evalDepth--;
        if(z){
            if(zeroEarly.size() >= zeroEarlyLimit) zeroEarly.clear();
            zeroEarly.insert(t, 1);
        }
        else{
            if(notZeroEarly.size() >= zeroEarlyLimit) notZeroEarly.clear();
            if(uint32_t* p = notZeroEarly.find(t)) *p = deathVersion;
            else notZeroEarly.insert(t, deathVersion);
        }
        return z;
    }
    // Appends the k-simplex t to a column (not yet a heap), unless it is zero at its own grade. All columns are
    // reduced at times >= the grades of their entries, so such entries can always be dropped.
    // Returns false, without appending, if t would be kept but is not strictly smaller than the entry parent in the
    // column order (see expandCrowded).
    bool appendTerm(std::vector<HE>& h, Code t, const HE* parent = nullptr){
        const int state = processedState(t);
        if(state < 0 ? !nonzeroAtBirth.contains(t) : zeroEarly.contains(t)) return true;
        const ClassInfo ti = info(t);
        if(ti.kind == ZERO) return true;
        const HE e{ti.grade, supSize(ti), t};
        if(parent && !heLess(e, *parent)) return false;
        // only for rows processed later (zeroEarly is read when a row is processed)
        if(state > 0 && zeroAtOwnGrade(t, ti)) return true;
        h.push_back(e);
        return true;
    }
    // Replaces a CROWDED_UP simplex by the sum over v in sigma_B of sigma ∪ {mu} \ {v} (see Kind).
    // For points in general position these terms have strictly lower grade. If rounding makes a kept term not
    // strictly smaller than c in the column order (only seen for points within ~1e-9 of a degenerate position), the
    // expansion could cycle; then c is not expanded but treated as a row from now on (counted in nonGenericEvents),
    // h is left unchanged, and false is returned. Every expansion thus strictly decreases the column, so reductions
    // always terminate.
    bool expandCrowded(std::vector<HE>& h, Code c, const ClassInfo& ci){
        assumeM();
        int v[MAXV], t[MAXV];
        unpackCode(c, m, v);
        const size_t first = h.size();
        const HE self{ci.grade, supSize(ci), c};
        for(int i = 0; i < m; i++){
            if(!(ci.supMask >> i & 1)) continue;
            int n2 = 0;
            bool placed = false;
            for(int j = 0; j < m; j++){
                if(j == i) continue;
                if(!placed && ci.mu < v[j]){ t[n2++] = ci.mu; placed = true; }
                t[n2++] = v[j];
            }
            if(!placed) t[n2++] = ci.mu;
            if(!appendTerm(h, packSorted(t, m), &self)){
                h.resize(first);
                nonGenericEvents++;
                notExpandable.insert(c, 1);
                ClassInfo row = ci;
                row.kind = UNCROWDED;
                cache.insert(c, row);
                return false;
            }
        }
        for(size_t i = first; i < h.size(); i++) std::push_heap(h.begin(), h.begin() + i + 1, heLess);
        return true;
    }
    int32_t getRow(Code c, const ClassInfo& ci){
        if(int32_t* p = rowIdOf.find(c)) return *p;
        const int32_t id = (int32_t)rows.size();
        rows.push_back({c, ci.grade, supSize(ci), INFINITY, 0, {}});
        rowIdOf.insert(c, id);
        return id;
    }
    void pushRow(std::vector<HE>& h, int32_t id){ pushHeap(h, {rows[id].birth, rows[id].sup, rows[id].code}); }

    // Fully expands the column h (consumed) at time d: the result holds only rows that are alive or die after d.
    void exhaustHeap(std::vector<HE>& h, double d, std::vector<int32_t>& out){
        out.clear();
        HE e;
        while(popPivot(h, e)){
            const ClassInfo ci = info(e.c);
            if(ci.kind == CROWDED_UP && expandCrowded(h, e.c, ci)) continue;
            const int32_t id = getRow(e.c, ci);
            if(rows[id].death <= d){
                for(int32_t j : rows[id].col) pushRow(h, j);
                continue;
            }
            out.push_back(id);   // final: everything still in h is smaller, and so is everything it expands to
        }
    }

    // Algorithm 2 with the swaps of Lines 19-23, at time deathT, like velocech.cpp's reduceUnc:
    // doNotTouch: returns true iff the column reduces to zero; otherwise stops at the first entry that cannot be
    //   expanded at time deathT and leaves it in the column.
    // !doNotTouch: the column is consumed; returns true iff some row got a new death time.
    bool reduce(std::vector<HE>& h, double& deathT, Code& label, bool doNotTouch){
        bool changed = false;
        HE e;
        while(popPivot(h, e)){
            const ClassInfo ci = info(e.c);
            if(ci.kind == CROWDED_UP && expandCrowded(h, e.c, ci)) continue;
            const int32_t id = getRow(e.c, ci);
            if(rows[id].death <= deathT){
                for(int32_t j : rows[id].col) pushRow(h, j);
                continue;
            }
            if(doNotTouch){ pushHeap(h, e); return false; }
            if(rows[id].death == INFINITY){   // case I: new pivot
                std::vector<int32_t> col;
                exhaustHeap(h, deathT, col);
                rows[id].death = deathT; rows[id].killer = label; rows[id].col.swap(col);
                deathVersion++;
                return true;
            }
            // case II: the row died later than deathT; swap columns and continue with the old one
            changed = true;
            scratch = h;
            std::vector<int32_t> col;
            exhaustHeap(scratch, deathT, col);
            const double oldDeath = rows[id].death;
            const Code oldKiller = rows[id].killer;
            for(int32_t j : rows[id].col) pushRow(h, j);
            rows[id].col.swap(col);
            rows[id].death = deathT; rows[id].killer = label;
            deathVersion++;
            deathT = oldDeath; label = oldKiller;
        }
        return doNotTouch ? true : changed;
    }

    // The smallest time at which the column col0 (a heap) reduces to zero, INFINITY if never (threshForZeroingOut).
    double threshFor(const std::vector<HE>& col0){
        scratch = col0;
        double T = -INFINITY;
        HE e;
        while(popPivot(scratch, e)){
            const ClassInfo ci = info(e.c);
            if(ci.kind == CROWDED_UP && expandCrowded(scratch, e.c, ci)) continue;
            const int32_t id = getRow(e.c, ci);
            if(rows[id].death == INFINITY) return INFINITY;
            T = std::max(T, rows[id].death);
            for(int32_t j : rows[id].col) pushRow(scratch, j);
        }
        return T;
    }

    // Skipping cofacets (velocech.cpp's tetrahedron skip, one degree up): the boundary of tau = rho ∪ {c} is the sum
    // of the boundaries of the other facets of rho ∪ {c, c'}. If all those have strictly lower grade, removing tau
    // does not change the space of boundaries at any grade. Candidates c' are those for which rho ∪ {c'} reduced to 0.
    bool trySkip(const int* v, int c, double g){
        assumeM();
        const double gMax = g*skipMargin;
        int pts[MAXV + 1];
        for(int t = (int)cands.size() - 1; t >= 0; t--){
            const Cand& cd = cands[t];
            if(!(cd.g < gMax)) continue;
            if(!(sqDist(c, cd.c) < gMax)) continue;
            bool ok = true;
            for(int i = 0; i < m && ok; i++){
                int n2 = 0;
                for(int j = 0; j < m; j++) if(j != i) pts[n2++] = v[j];
                pts[n2++] = c; pts[n2++] = cd.c;
                if(!(mebGrade(pts, n2) < gMax)) ok = false;
            }
            if(ok) return true;
        }
        return false;
    }

    // tau = rho ∪ {c} (sorted, m+1 vertices) with circumscribed ball bt: is tau self-crowded (Line 15)?
    bool selfCrowded(const int* tau, const Ball& bt){
        assumeM();
        const int mt = m + 1;
        if(mt >= 4 && !bt.degenerate){
            double mn = bt.lam[0];
            for(int i = 1; i < mt; i++) mn = std::min(mn, bt.lam[i]);
            if(mn > lamEps) return false;   // the same fast path as in meb()
        }
        Ball mb;
        meb(tau, mt, mb);
        return mb.m < mt;
    }

    void processRow(const int* v, Code code){
        assumeM();
        nRows++;
        if(zeroEarly.contains(code)){                      // already known to be zero at its grade (Line 12)
            zeroEarly.erase(code);
            return;
        }
        const ClassInfo ci = classify(v, code);
        if(ci.kind == ZERO) return;                        // Lines 5-6
        // Line 12: is rho zero at its own grade?
        work.clear();
        if(ci.kind != CROWDED_UP || !expandCrowded(work, code, ci)){
            cache.insert(code, ci);
            getRow(code, ci);
            work.push_back({ci.grade, supSize(ci), code});
        }
        double t = ci.grade;
        Code noLabel = 0;
        if(reduce(work, t, noLabel, true)) return;
        nonzeroAtBirth.insert(code, 1);
        cache.insert(code, ci);
        nLoops++;
        colRho = work;                                     // rho, partially reduced at its grade (columnSingleEdge)
        double T = threshFor(colRho);                      // upper threshold: rho is zero from time T on
        const int a = v[0];
        Ball cr;
        circumBall(v, m, cr);                              // the circumscribed (Gabriel) ball of rho, for Lemma 4.2
        const bool rhoSelfCrowded = __builtin_popcount(ci.supMask) < m;
        double diamThreshold = 0;                          // lower threshold (Lemma 4.2)
        cands.clear();
        int tau[MAXV + 1], f[MAXV + 1];
        // Line 14: the cofacets rho ∪ {c} by increasing distance from a
        for(uint16_t c : nborsSortedByDist[a]){
            bool inRho = false;
            for(int i = 1; i < m; i++) if(v[i] == c) inRho = true;
            if(inRho) continue;
            // Line 16: every remaining cofacet has grade >= |ac|^2 > T, and rho is zero at that grade
            if(sqDist(a, c) > T) break;
            const int pc = insertSorted(v, m, c, tau);
            Ball bt;
            circumBall(tau, m + 1, bt);
            if(!cr.degenerate && insideClearly(cr, c)){
                // Lemma 4.2, generalized: c is inside the circumscribed ball of rho, so every rho ∪ {s} whose
                // circumscribed ball is not larger than that of tau is crowded
                if(!bt.degenerate){
                    diamThreshold = std::max(diamThreshold, bt.grade);
                    if(T < diamThreshold*(1 - diamMargin)) break;
                }
                if(!rhoSelfCrowded) continue;              // then c is inside the MEB of rho, so tau is self-crowded
            }
            if(selfCrowded(tau, bt)) continue;             // Line 15
            const double g = bt.grade;                     // not self-crowded: the MEB is the circumscribed ball
            if(g < diamThreshold*(1 - diamMargin)) continue;
            if(g > T) continue;
            if(trySkip(v, c, g)){ nSkipped++; continue; }
            nReduced++;
            // Lines 17-23: reduce the boundary of tau, with rho replaced by its partial reduction
            work.clear();
            for(int j = 0; j <= m; j++){
                if(j == pc) continue;
                int n2 = 0;
                for(int l = 0; l <= m; l++) if(l != j) f[n2++] = tau[l];
                appendTerm(work, packSorted(f, m));
            }
            work.insert(work.end(), colRho.begin(), colRho.end());
            std::make_heap(work.begin(), work.end(), heLess);
            double dT = g;
            Code label = packSorted(tau, m + 1);
            if(reduce(work, dT, label, false)){
                T = threshFor(colRho);
                if(T < diamThreshold*(1 - diamMargin)) break;
            }
            else cands.push_back({(int)c, g});
        }
    }

    // the (k-1)-subsets of W (positions >= start) whose pairwise edges all come before edge curEdge
    void enumerate(const std::vector<int>& W, int start, int depth, int* chosen, int p, int q){
        assumeM();
        if(depth == k - 1){
            int v[2*MAXV];   // (oversized only to silence a false -Warray-bounds in std::sort)
            v[0] = p; v[1] = q;
            for(int i = 0; i < m - 2; i++){ v[2 + i] = chosen[i]; curPos[i] = posInW[chosen[i]]; }   // depth == k-1 == m-2
            std::sort(v, v + m);
            processRow(v, packSorted(v, m));
            return;
        }
        for(int i = start; i < (int)W.size(); i++){
            const int y = W[i];
            bool ok = true;
            for(int j = 0; j < depth; j++) if(edgeIndices[pairIndex(y, chosen[j])] >= curEdge){ ok = false; break; }
            if(!ok) continue;
            chosen[depth] = y;
            enumerate(W, i + 1, depth + 1, chosen, p, q);
        }
    }
};

static void printUsageAndExit(const char* prog){
    std::cerr << "Usage: " << prog << " <input_file> [output_file] [--maxdim K] [--generic-h1]\n"
              << "\n"
              << "input_file:   an ascii point cloud (first line: the ambient dimension d; then one point per line)\n"
              << "output_file:  optional. One bar per line: 'degree birth death', as squared Čech diameters;\n"
              << "              'inf' for the bar that never dies. Without it, the bars go to standard output.\n"
              << "--maxdim K:   compute degrees 0..K (default 2). Degrees >= d are always zero for points in R^d\n"
              << "              and are not computed. At most " << MAXDEGREE << ".\n"
              << "--generic-h1: compute degree 1 with the general code for degree >= 2 instead of velocech.cpp's\n"
              << "              (slower; for testing the general code).\n";
    std::exit(1);
}

int main(int argc, char** argv) {
    std::string input_filename, output_filename;
    int maxDim = 2;
    bool genericH1 = false;
    std::vector<std::string> positional;
    for(int i = 1; i < argc; i++){
        const std::string s = argv[i];
        if(s == "-h" || s == "--help") printUsageAndExit(argv[0]);
        else if(s == "--maxdim"){
            if(i + 1 >= argc) printUsageAndExit(argv[0]);
            maxDim = std::atoi(argv[++i]);
        }
        else if(s == "--generic-h1") genericH1 = true;
        else positional.push_back(s);
    }
    if(positional.empty() || positional.size() > 2 || maxDim < 0) printUsageAndExit(argv[0]);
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
    if(maxDim > MAXDEGREE){
        std::cerr << "Degrees above " << MAXDEGREE << " are not supported; computing up to " << MAXDEGREE << "\n";
        maxDim = MAXDEGREE;
    }
    if(maxDim > dim - 1){
        std::cerr << "Degrees >= " << dim << " are zero for points in R^" << dim << "; computing up to " << dim - 1 << "\n";
        maxDim = dim - 1;
    }
    maxDim = std::min(maxDim, noOfPoints - 2);
    tempCol.init(noOfPairs);
    exhCol.init(noOfPairs);
    std::cerr << noOfPoints << " points in dimension " << dim << ", degrees 0.." << maxDim << "\n";
    coords.resize((size_t)noOfPoints*dim);
    for(int a=0; a<noOfPoints; a++) for(int l=0; l<dim; l++) coords[(size_t)a*dim+l] = pointCloud[a][l];
    auto start = std::chrono::steady_clock::now();
    if(maxDim >= 2 && noOfPoints <= maxPointsForDistMatrix){
        std::vector<double> mat((size_t)noOfPoints*noOfPoints);
        #pragma omp parallel for schedule(dynamic, 16)
        for(phat::index a = 0; a < noOfPoints; a++) for(phat::index b = 0; b < noOfPoints; b++) mat[a*noOfPoints + b] = sqDistCompute(a, b);
        distMat.swap(mat);
    }
    allSortedDistances();
    nborsSortedByDist = sortedDistancesFromEachPoint();
    auto end = std::chrono::steady_clock::now();
    std::cerr << "Time for distances: " << std::chrono::duration<double>(end - start).count() << " seconds\n";

    std::vector<std::vector<std::pair<double, double>>> bars(maxDim + 1);
    start = std::chrono::steady_clock::now();
    std::vector<double> h0Deaths;
    std::vector<Code> negativeEdges, killers;
    H0(h0Deaths, negativeEdges);
    for(double d : h0Deaths) bars[0].push_back({0.0, d});
    bars[0].push_back({0.0, INFINITY});
    end = std::chrono::steady_clock::now();
    std::cerr << "Degree 0: " << std::chrono::duration<double>(end - start).count() << " seconds\n";
    if(maxDim >= 1){
        start = std::chrono::steady_clock::now();
        if(!genericH1){
            for(const auto& [b, d] : H1velocech(killers)) bars[1].push_back({b, d < 0 ? INFINITY : d});
            std::cerr << "Degree 1: " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                      << " seconds. Cofaces skipped: " << noOfSkipped << ", reduced: " << noOfReduced << "\n";
        }
        else{
            GenericDegree gd(1, negativeEdges);
            gd.run();
            bars[1] = gd.bars();
            killers = gd.killers();
            std::cerr << "Degree 1 (generic): " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                      << " seconds. Rows: " << gd.nRows << ", coface loops: " << gd.nLoops << ", cofaces skipped: "
                      << gd.nSkipped << ", reduced: " << gd.nReduced << "\n";
        }
    }
    for(int k = 2; k <= maxDim; k++){
        start = std::chrono::steady_clock::now();
        GenericDegree gd(k, killers);
        gd.run();
        bars[k] = gd.bars();
        killers = gd.killers();
        std::cerr << "Degree " << k << ": " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                  << " seconds. Rows: " << gd.nRows << ", coface loops: " << gd.nLoops << ", cofaces skipped: "
                  << gd.nSkipped << ", reduced: " << gd.nReduced << ", uncrowded rows met: " << gd.noOfRows() << "\n";
        if(gd.nKillersCrowded > 0)
            std::cerr << "Warning: " << gd.nKillersCrowded << " killers of degree " << k-1 << " are crowded (input not in general position?)\n";
    }
    if(nonGenericEvents > 0)
        std::cerr << "Warning: " << nonGenericEvents << " situations that cannot occur for points in general position;"
                  << " degrees >= 2 may be wrong\n";

    std::ofstream file;
    if(!output_filename.empty()){
        file.open(output_filename);
        if(!file.is_open()){ std::cerr << "Error: could not open '" << output_filename << "' for writing\n"; return 1; }
    }
    std::ostream& out = output_filename.empty() ? std::cout : file;
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    for(int k = 0; k <= maxDim; k++){
        std::sort(bars[k].begin(), bars[k].end());
        for(const auto& [b, d] : bars[k]){
            if(!(d > b)) continue;
            out << k << " " << b << " ";
            if(d == INFINITY) out << "inf\n"; else out << d << "\n";
        }
    }
    return 0;
}
