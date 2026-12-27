// velocech_density: degree-1 Čech persistence of every codensity slice of a point cloud.
//
// Given a point cloud P in R^d and a codensity function f on P (low values = dense), the slice at height t is
// P_t = {p in P : f(p) <= t}. For every value t taken by f, this program computes the H1 barcode of the Čech
// filtration of P_t (squared diameters, as velocech does), and optionally the vertical maps between consecutive
// slices. Together these describe the 2-parameter persistence module (codensity x Čech radius).
//
// Instead of running velocech once per slice, the points are inserted one at a time in order of increasing
// codensity, and velocech's reduction is updated. In short, when a point v is inserted:
//   - The minimum spanning tree (MST) of the slice gains the edges from v and loses a set R of old edges.
//     velocech treats MST edges as zero. Edges that are in the MST of the current slice but not in the MST of the
//     whole cloud ("passengers") will leave the tree later, so they are not zeroed out: they stay in the stored
//     columns, and are only treated as zero when deciding whether something is zero. This keeps every stored
//     representation correct when a tree edge is removed.
//   - A removed tree edge r becomes positive and runs its coface loop. An old edge e has to resume its coface
//     loop only if e crosses the cut of r (r lies on the tree path between the endpoints of e) and e is shorter
//     than the time Z_r at which the new cycle through r dies.
//   - The new point brings new edges (each runs its coface loop), new triangles vab for old edges ab whose loop
//     already went past the grade of vab (reduced unless the loop of va or vb already did), and old edges ab with
//     v in their diametral ball become crowded.
//
// Usage: velocech_density [options] <input> [output]
// Output (the file output, or standard output if it is omitted): a sub-bifiltration of the codensity x Čech
// bifiltration with the same H1 (all vertices, a few of the edges and triangles), in scc2020 format. mpfree turns it
// into a minimal presentation of the 2-parameter module. See writeScc.
// Options:
//   --percentile P     codensity -sum_q exp(-|p-q|^2/sigma^2) with sigma the P-th percentile of the nonzero
//                      pairwise distances (default, with P = 0.1, as in Alonso-Kerber-Lam-Lesnick)
//   --sigma S          the same codensity with a given sigma
//   --knn K            codensity = squared distance to the K-th nearest neighbour
//   --function FILE    codensity read from FILE: one value per line, in the order of the input points
//   --history FILE     write the bar history (the H1 barcodes of all slices, see below)
//   --codensity FILE   write, for each input point: its codensity and its rank in the insertion order
//   --maps FILE        write the maps between consecutive slices (see "Maps" below)
//   --no-scc           do not record or write the scc2020 output (for runs that only need the other outputs)
// Bar history (--history): for each slice (each distinct codensity value t, increasing), a line
//   slice <j> t <t> points <number of points in the slice>
// followed by one line per bar that appeared or whose death changed since the previous slice:
//   <birth^2> <death^2 or inf> <a> <b>
// where a and b are the endpoints (0-based indices in the input) of the edge that carries the bar.
// The barcode of slice j is: for each edge, the last line for it at or before slice j, except lines with
// death == birth (a bar that has become zero-length, i.e. disappeared).
//
// Maps (--maps): in velocech's presentation of a slice, each bar edge e stands for the class of its fundamental
// cycle: e plus the path between its endpoints in the MST of the slice. When inserting v removes the tree edge r,
// the map to the new slice sends e to e + r for every old bar edge e whose tree path went through r (e crosses the
// cut of r), and fixes all other generators. Each removed tree edge gives one line
//   map <slice> <inserted point> <r_a> <r_b> <|r|^2> <Z_r> <m> <e1_a> <e1_b> ... <em_a> <em_b>
// where <slice> is the new slice and e1, ..., em are the old bar edges that map to e + r. Only edges with
// |e|^2 < Z_r are listed: the class of r is zero from Z_r on, so for the others the correction is zero. Points with
// the same codensity give several lines for one slice; the map between the slices is their composition, in order.
// This generator basis is not a barcode basis: when a bar dies, its class becomes a combination of older classes,
// not zero, so matrices between barcodes need an extra change of basis.

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <utility>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <string>
#include "phat_helper_functions.h"
#include <cstring>
#include <charconv>
#include "inputs.h"
#ifdef _WIN32
#include <io.h>      // _setmode: the scc2020 output on standard output must not get CRLF line endings
#include <fcntl.h>
#endif
#ifdef _OPENMP
#include <parallel/algorithm>
#endif
using namespace phat;

class edge;
// True iff the angle opposite the side with squared length c is clearly obtuse (a, b: the other two squared sides).
// See velocech.cpp for the choice of margin.
const double obtuseMargin = 1e-10;
const double diamMargin = 1e-10;
inline bool obtuse(double a, double b, double c){ return a + b < c*(1 - obtuseMargin); }

std::vector<std::vector<uint16_t>> nborsSortedByDist;    // for each point p, the other points sorted by distance to p
std::vector<int32_t> edgeIndices;                          // edgeIndices[pairIndex(a, b)] = position of edge ab in edges

int dim;
std::vector<double> coords;   // point a is coords[a*dim .. a*dim+dim-1]; points are numbered by insertion order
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
// In dimension >= 16 (if it fits in memory), all squared distances are stored once the points are in insertion
// order: a coface loop then reads two rows of this matrix instead of computing long sums. The values are the same
// as sqDistCoords (sqDistLong is not inlined, so its rounding is the same everywhere). In dimension 10 the matrix
// was slower (cache misses outside the two rows cost more than the arithmetic); in dimension 20 it was faster.
std::vector<double> distMatrix;
phat::index distStride = 0;
inline double sqDist(phat::index a, phat::index b){
    if(distStride) return distMatrix[a*distStride + b];
    return sqDistCoords(a, b);
}

int32_t noOfPoints;
phat::index noOfPairs;
inline phat::index pairIndex(phat::index a, phat::index b){
    if(a > b) std::swap(a, b);
    return a*noOfPoints - a*(a+1)/2 + (b - a - 1);
}
int32_t present = 0;   // the points 0 .. present-1 have been inserted
bit_tree_column tempCol;

// The first point m (in order of distance from p) among the points 0 .. lim-1 that lies clearly inside the diametral
// ball of pq, or -1 if there is none. This is the witness that makes pq crowded.
inline int32_t witnessAmong(phat::index p, phat::index q, int32_t lim){
    const double distance = sqDist(p, q);
    for(phat::index m : nborsSortedByDist[p]){
        if(m == q) break;
        if(m >= lim) continue;
        if(obtuse(sqDist(p, m), sqDist(m, q), distance)) return (int32_t)m;
    }
    return -1;
}

// edgeInfo1 values:
//   >= 0 : crowded (representation edgeInfo1 + edgeInfo2, from a witness), or dead with at most two entries
//   -1   : zero (edgeInfo2 == -1): in the MST of the whole cloud, or its representation is empty
//   -2   : dead, with its representation in cols[edgeInfo2]
//   -3   : uncrowded and alive (it carries a bar that has not died yet)
//   -4   : passenger: in the MST of the current slice, but not in the MST of the whole cloud
//   -5   : not present yet (one of its endpoints has not been inserted)
const int32_t ALIVE = -3, PASSENGER = -4, ABSENT = -5;

// witnessOf[a*noOfPoints + b] = witnessOf[b*noOfPoints + a]: the witness m that computemu found for a crowded edge ab
// (m in the diametral ball of ab, so ab = am + mb from its birth on), or NO_WITNESS. A bar edge that becomes crowded
// later (a point inserted into its ball) has no witness here. Used by the witness skip in runLoop. A full matrix so
// that the coface loop of pq reads only rows p and q.
const uint16_t NO_WITNESS = 0xFFFF;
std::vector<uint16_t> witnessOf;

std::vector<edge> edges;
// Slots: the edges that carry a bar (uncrowded edges that are not in the MST when they appear, or that leave it),
// and crowded edges once they have run a coface loop. Per slot:
std::vector<double> deathTimes;    // death of the bar (-1: not dead); -1 for crowded edges
std::vector<int32_t> slotEdge;     // the edge
std::vector<double> slotCover;     // the coface loop of the edge has handled all cofaces of grade <= slotCover
std::vector<double> slotLen;       // squared length of the edge
std::vector<uint8_t> slotIsBar;
std::vector<double> lastReported;  // last death written to the output (NaN: none)
std::vector<uint8_t> slotDirty;
std::vector<int32_t> dirtySlots;
// Per point p: the slots of the edges pq with p < q, with a copy of what step 4 of insertPoint reads (q, the length
// and the cover), so that the scan there is sequential in memory.
struct OwnedSlot { int32_t q; int32_t s; double len; double cov; };
std::vector<std::vector<OwnedSlot>> ownedSlots;
std::vector<int32_t> slotPos;                   // position of the slot in ownedSlots of its first endpoint
std::vector<double> ownedMax;                   // per point: max over its slots of max(slotLen, slotCover)
std::vector<column> cols;                       // columns of edges with edgeInfo1 == -2
#define COLM(e) (cols[(e).edgeInfo2])

class edge
{
    public:
        int32_t edgeInfo1;                     // during sorting, edgeInfo1 and edgeInfo2 hold the sort key
        int32_t edgeInfo2;
        int32_t slot;                          // index into the slot arrays, or -1
        std::pair<uint16_t, uint16_t> points;  // points.first < points.second
        double distance() const { return sqDist(points.first, points.second); }
        double deathTime() const { return slot < 0 ? -1.0 : deathTimes[slot]; }
        void setDeath(double d){
            deathTimes[slot] = d;
            if(slotIsBar[slot] && !slotDirty[slot]){ slotDirty[slot] = 1; dirtySlots.push_back(slot); }
        }

        // should only be called if edgeInfo1 >= -1
        void simplifyCrowded(){
            double myDist = -1;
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
        // Returns true iff the edge is uncrowded among the present points. Otherwise stores the witness pair.
        bool computemu(phat::index pIndex, phat::index qIndex){
            const int32_t m = witnessAmong(pIndex, qIndex, present);
            if(m >= 0){
                edgeInfo1 = edgeIndices[pairIndex(m, pIndex)];
                edgeInfo2 = edgeIndices[pairIndex(m, qIndex)];
                witnessOf[pIndex*noOfPoints + qIndex] = witnessOf[qIndex*noOfPoints + pIndex] = (uint16_t)m;
                return false;
            }
            edgeInfo1 = ALIVE;
            edgeInfo2 = 0;
            return true;
        }

        // Should only be called when edgeInfo1 == -2. See velocech.cpp.
        void simplifyUnc(){
            if(COLM(*this).empty()){
                return;
            }
            const edge& edgeM = edges[COLM(*this).back()];
            if(edgeM.edgeInfo1 == ALIVE || edgeM.edgeInfo1 == PASSENGER || edgeM.deathTime() > deathTime()){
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
static_assert(sizeof(edge) == 16, "edge should be 16 bytes");

bit_tree_column exhCol;

// See velocech.cpp. Passengers are never expanded, so they stay in the column.
void exhaust(column& col, double d){
    if(col.empty()) return;
    exhCol.add_col(col);
    column kept;
    while(!exhCol.is_empty()){
        const phat::index m = exhCol.get_max_index();
        exhCol.add_index(m);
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
            kept.push_back(m);
        }
    }
    std::reverse(kept.begin(), kept.end());
    col.swap(kept);
}

long long passengerAnomalies = 0;   // should stay 0: a passenger can never be the largest entry of a cycle
std::vector<phat::index> parked;

// Reduces bitCol at time deathT. See velocech.cpp for the two modes.
// Passengers count as zero: they are set aside while reducing. In doNotTouchOtherColumns mode they are put
// back if the column turns out to be nonzero, and *usedPassengers tells whether any were set aside when it
// is zero (then the column is only zero as long as those passengers stay in the spanning tree).
// In the other mode the column is a cycle, and the largest entry of a nonzero cycle is never a passenger.
bool reduceUnc(bit_tree_column* bitCol, double& deathT, bool doNotTouchOtherColumns, bool* usedPassengers = nullptr){
    bool returnVal = false;
    parked.clear();
    while(!bitCol->is_empty()){
        phat::index m = bitCol->get_max_index();
        if(edges[m].edgeInfo1 == PASSENGER){
            bitCol->add_index(m);
            parked.push_back(m);
            continue;
        }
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
        if(!parked.empty()){
            if(!doNotTouchOtherColumns) passengerAnomalies++;
            for(phat::index p : parked) bitCol->add_index(p);
            parked.clear();
            if(!doNotTouchOtherColumns) m = bitCol->get_max_index();
        }
        if(doNotTouchOtherColumns){
            return false;
        }
        bitCol->add_index(m);
        // found new pivot
        if(edges[m].edgeInfo1 == ALIVE){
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
        else{
            passengerAnomalies++;   // m is neither expandable, alive nor dead later: cannot happen
        }
    }
    if(!doNotTouchOtherColumns){
        if(!parked.empty()){ passengerAnomalies++; parked.clear(); }
        return returnVal;
    }
    if(usedPassengers) *usedPassengers = !parked.empty();
    parked.clear();
    return true;
}

// The time at which edge i becomes zero (passengers count as zero), given the current representations.
// INFINITY if it never does.
double threshForZeroingOut(phat::index i){
    double thresh = -INFINITY;
    tempCol.clear();
    tempCol.add_index(i);
    while(!tempCol.is_empty()){
        phat::index m = tempCol.get_max_index();
        if(edges[m].edgeInfo1 == PASSENGER){
            tempCol.add_index(m);
            continue;
        }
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

// Squared circumdiameter of a triangle with squared side lengths x, y, z. See velocech.cpp.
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

// See velocech.cpp: skipping cofaces using a tetrahedron whose other three faces have lower grade.
const double skipMargin = 1 - 1e-12;

// While sorting, the squared length of an edge is kept in the first 8 bytes (edgeInfo1 and edgeInfo2).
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
            setSortKey(e, sqDist(i, j));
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
}

void computeEdgeIndices(){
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

////////////////////////////////////////////
////        Slots and coface loops       ////
////////////////////////////////////////////

int32_t newSlot(phat::index e, bool isBar, double cover){
    const int32_t s = (int32_t)deathTimes.size();
    edges[e].slot = s;
    deathTimes.push_back(-1);
    slotEdge.push_back((int32_t)e);
    slotCover.push_back(cover);
    const double len = edges[e].distance();
    slotLen.push_back(len);
    slotIsBar.push_back(isBar ? 1 : 0);
    lastReported.push_back(std::numeric_limits<double>::quiet_NaN());
    slotDirty.push_back(0);
    if(isBar){ slotDirty[s] = 1; dirtySlots.push_back(s); }
    const phat::index p = edges[e].points.first;
    slotPos.push_back((int32_t)ownedSlots[p].size());
    ownedSlots[p].push_back({(int32_t)edges[e].points.second, s, len, cover});
    ownedMax[p] = std::max(ownedMax[p], std::max(len, cover));
    return s;
}
inline double coverOf(phat::index e){ return edges[e].slot < 0 ? -INFINITY : slotCover[edges[e].slot]; }
// Sets the cover of slot s (and its copy in ownedSlots).
inline void putCover(int32_t s, double cover){
    slotCover[s] = cover;
    const phat::index p = edges[slotEdge[s]].points.first;
    ownedSlots[p][slotPos[s]].cov = cover;
    ownedMax[p] = std::max(ownedMax[p], cover);
}
void setCover(phat::index e, double cover){
    if(edges[e].slot < 0) newSlot(e, false, cover);
    else putCover(edges[e].slot, std::max(slotCover[edges[e].slot], cover));
}

bit_tree_column bitColumnSingleEdge, bitColumnpqr;
struct Cand { int32_t c; double g, pc, qc; };   // c, grade of pqc, |pc|^2, |qc|^2
std::vector<Cand> zeroCofaces;
long long noOfWitnessSkipped = 0, noOfSkipped = 0, noOfReduced = 0, noOfLoops = 0, noOfResumed = 0, noOfRemoved = 0,
          noOfNewlyCrowded = 0,
          noOfNewCofaces = 0;

// What the scc2020 export needs (see writeScc): the triangles whose reduction changed something (a new pivot or a
// swap of deaths), the edges that were ever in the spanning tree, and the witnesses of removed tree edges that are
// crowded when they leave the tree. Everything else is recomputed at the end.
bool exportScc = false;
struct TriRec { uint16_t a, b, c; double g; };   // vertices a < b < c (insertion order) and the grade used
std::vector<TriRec> changedTris;
std::vector<int32_t> everTree;
std::vector<std::pair<int32_t, int32_t>> removedWitness;   // (edge, witness)
void recordTriangle(phat::index x, phat::index y, phat::index z, double g){
    if(x > y) std::swap(x, y);
    if(y > z) std::swap(y, z);
    if(x > y) std::swap(x, y);
    changedTris.push_back({(uint16_t)x, (uint16_t)y, (uint16_t)z, g});
}

// The coface loop of velocech for edge i, among the present points, skipping the cofaces of grade <= lo
// (handled by an earlier run of this loop). Records how far the loop got.
// Returns the zero-out threshold at the end of the loop (-infinity if i is zero when it appears). Every coface of i
// of grade <= that value (and > lo) was reduced or skipped by the tetrahedron rule, which is what step 6 of
// insertPoint needs. The cover can be larger (infinity when the loop ran through all points): cofaces above the
// threshold are skipped because they do not matter for i, but they may matter for their other edges.
double runLoop(phat::index i, double lo){
    edge& edg = edges[i];
    double pq = edg.distance();
    bitColumnSingleEdge.add_index(i);
    bool usedPassengers = false;
    if(reduceUnc(&bitColumnSingleEdge, pq, true, &usedPassengers)){
        // zero when it appears. Only forget the representation if that does not depend on passengers.
        if(!usedPassengers){
            edg.edgeInfo1 = -1;
            edg.edgeInfo2 = -1;
        }
        return -INFINITY;
    }
    noOfLoops++;
    const phat::index pIndex = edg.points.first;
    const phat::index qIndex = edg.points.second;
    column columnSingleEdge = {};
    bitColumnSingleEdge.get_col_and_clear(columnSingleEdge);
    double threshold = threshForZeroingOut(i);
    double diamThreshold = 0;
    zeroCofaces.clear();
    // The witness of pq itself (if pq is crowded), for the witness skip below.
    const uint16_t mPQ = witnessOf[pIndex*noOfPoints + qIndex];
    const double pmPQ = mPQ == NO_WITNESS ? 0 : sqDist(pIndex, mPQ), qmPQ = mPQ == NO_WITNESS ? 0 : sqDist(qIndex, mPQ);
    const std::vector<uint16_t>& nborsP = nborsSortedByDist[pIndex];
    phat::index j = 0;
    for(; j < (phat::index)nborsP.size(); j++){
        const phat::index rIndex = nborsP[j];
        if(rIndex == qIndex || rIndex >= present){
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
        if(pqrDiameter <= lo){
            continue;
        }
        {
            const double gMax = pqrDiameter*skipMargin;
            bool skip = false;
            // First the tetrahedron skip with the cofaces of this loop known to reduce to zero (cheap when it
            // succeeds, usually on the most recent entry). Then the witness skip (O(1)): if an edge of pqr, say pr,
            // is crowded with witness m, then
            //   d(pqr) = d(prm) + d(pqm) + d(qrm),
            // where the witness triangle prm reduces to zero (pr = pm + mr from its birth on). If pqm and qrm have
            // smaller grades, they reduce to zero at the grade of pqr in the final state (by induction on the
            // grade), so pqr changes nothing. This is the tetrahedron skip with c = m, without needing pqm to be a
            // zero coface of this loop.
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
            if(mPQ != NO_WITNESS && mPQ != rIndex){
                const double rm = sqDist(rIndex, mPQ);
                skip = triGrade(pr, rm, pmPQ) < gMax && triGrade(qr, rm, qmPQ) < gMax;
            }
            if(!skip){
                const uint16_t m = witnessOf[pIndex*noOfPoints + rIndex];
                if(m != NO_WITNESS && m != qIndex){
                    const double pm = sqDist(pIndex, m), qm = sqDist(qIndex, m), rm = sqDist(rIndex, m);
                    skip = triGrade(pq, qm, pm) < gMax && triGrade(qr, rm, qm) < gMax;
                }
            }
            if(!skip){
                const uint16_t m = witnessOf[qIndex*noOfPoints + rIndex];
                if(m != NO_WITNESS && m != pIndex){
                    const double pm = sqDist(pIndex, m), qm = sqDist(qIndex, m), rm = sqDist(rIndex, m);
                    skip = triGrade(pq, pm, qm) < gMax && triGrade(pr, rm, pm) < gMax;
                }
            }
            if(skip){
                // pqr reduces to zero at its grade (in the final state), so it can serve the tetrahedron skip
                // like a coface that was reduced to zero.
                noOfSkipped++;
                noOfWitnessSkipped++;
                zeroCofaces.push_back({(int32_t)rIndex, pqrDiameter, pr, qr});
                continue;
            }
            noOfReduced++;
        }
        phat::index prIndex = edgeIndices[pairIndex(pIndex, rIndex)];
        phat::index qrIndex = edgeIndices[pairIndex(qIndex, rIndex)];
        bitColumnpqr.add_index(prIndex);
        bitColumnpqr.add_index(qrIndex);
        bitColumnpqr.add_col(columnSingleEdge);
        const double grade = pqrDiameter;   // reduceUnc may overwrite pqrDiameter when it swaps
        const bool changedSomething = reduceUnc(&bitColumnpqr, pqrDiameter, false);
        if(!changedSomething){
            zeroCofaces.push_back({(int32_t)rIndex, pqrDiameter, pr, qr});
        }
        else{
            if(exportScc) recordTriangle(pIndex, qIndex, rIndex, grade);
            threshold = threshForZeroingOut(i);
            if(threshold < diamThreshold*(1 - diamMargin)){
                break;
            }
        }
    }
    // Even if the loop went through all points, it skipped the cofaces of grade > threshold, so the cover is the
    // threshold (if the zero-out time of i rises later, the loop resumes from there).
    setCover(i, std::max(threshold, lo));
    return threshold;
}

// Reduces the boundary of the triangle with edges e1, e2, e3 at the given grade.
void reduceTriangle(phat::index e1, phat::index e2, phat::index e3, double grade){
    bitColumnpqr.add_index(e1);
    bitColumnpqr.add_index(e2);
    bitColumnpqr.add_index(e3);
    const double g = grade;
    if(reduceUnc(&bitColumnpqr, grade, false) && exportScc){
        const phat::index a = edges[e1].points.first, b = edges[e1].points.second;
        const phat::index c = (edges[e2].points.first == a || edges[e2].points.first == b) ? edges[e2].points.second
                                                                                     : edges[e2].points.first;
        recordTriangle(a, b, c, g);
    }
}

////////////////////////////////////////////
////       Inserting a point             ////
////////////////////////////////////////////

std::vector<int32_t> fullTree;   // MST of the whole cloud (sorted edge indices)
std::vector<int32_t> tree;       // MST of the current slice (sorted edge indices)
std::vector<int32_t> ufParent;
int32_t ufFind(int32_t x){ while(ufParent[x] != x){ ufParent[x] = ufParent[ufParent[x]]; x = ufParent[x]; } return x; }
std::vector<double> dv;          // squared distances from the new point
std::vector<double> handledV;    // handledV[a] = final zero-out threshold of the loop of the new edge av
std::vector<int32_t> originalIndex;   // originalIndex[point] = its index in the input
std::ofstream mapsOut;
int64_t currentSlice = 0;

void insertPoint(int32_t v){
    const int32_t k = v;          // number of points already present
    present = v + 1;
    if(k == 0) return;
    for(int32_t a = 0; a < k; a++) dv[a] = sqDist(a, v);

    // 1. The new MST: Kruskal on the old tree and the edges from v.
    std::vector<int32_t> vEdges(k);
    for(int32_t a = 0; a < k; a++) vEdges[a] = edgeIndices[pairIndex(a, v)];
    std::sort(vEdges.begin(), vEdges.end());
    std::vector<int32_t> merged(tree.size() + vEdges.size());
    std::merge(tree.begin(), tree.end(), vEdges.begin(), vEdges.end(), merged.begin());
    for(int32_t a = 0; a <= k; a++) ufParent[a] = a;
    std::vector<int32_t> newTree;
    newTree.reserve(k);
    for(int32_t e : merged){
        const int32_t x = ufFind(edges[e].points.first), y = ufFind(edges[e].points.second);
        if(x != y){
            ufParent[x] = y;
            newTree.push_back(e);
            if((int32_t)newTree.size() == k) break;
        }
    }
    std::sort(newTree.begin(), newTree.end());
    std::vector<int32_t> removed;
    std::set_difference(tree.begin(), tree.end(), newTree.begin(), newTree.end(), std::back_inserter(removed));
    noOfRemoved += (long long)removed.size();

    // For each removed edge r: the two sides of the old tree without r.
    std::vector<std::vector<char>> side;
    if(!removed.empty()){
        std::vector<std::vector<int32_t>> adj(k);
        for(int32_t e : tree){
            adj[edges[e].points.first].push_back(edges[e].points.second);
            adj[edges[e].points.second].push_back(edges[e].points.first);
        }
        for(int32_t r : removed){
            const int32_t a = edges[r].points.first, b = edges[r].points.second;
            std::vector<char> s(k, 0);
            std::vector<int32_t> stack = {a};
            s[a] = 1;
            while(!stack.empty()){
                const int32_t x = stack.back(); stack.pop_back();
                for(int32_t y : adj[x]){
                    if(s[y] || (x == a && y == b) || (x == b && y == a)) continue;
                    s[y] = 1; stack.push_back(y);
                }
            }
            side.push_back(std::move(s));
        }
    }

    // 2. The new edges av.
    std::vector<int32_t> loopJobs;
    for(int32_t e : vEdges){
        edge& E = edges[e];
        if(std::binary_search(newTree.begin(), newTree.end(), e)){
            if(exportScc) everTree.push_back(e);
            const bool permanent = std::binary_search(fullTree.begin(), fullTree.end(), e);
            E.edgeInfo1 = permanent ? -1 : PASSENGER;
            E.edgeInfo2 = permanent ? -1 : 0;
        }
        else{
            if(E.computemu(E.points.first, E.points.second)) newSlot(e, true, -INFINITY);
            loopJobs.push_back(e);
        }
    }
    // 3. The removed tree edges become positive (or crowded, with witness v).
    for(int32_t r : removed){
        edge& E = edges[r];
        if(E.computemu(E.points.first, E.points.second)) newSlot(r, true, -INFINITY);
        else if(exportScc){
            const edge& W = edges[E.edgeInfo1];   // the edge from the witness to points.first
            removedWitness.push_back({r, W.points.first == E.points.first ? W.points.second : W.points.first});
        }
        loopJobs.push_back(r);
    }
    std::sort(loopJobs.begin(), loopJobs.end());

    // 4. Old edges ab: if v is in the diametral ball of ab, ab becomes crowded. Also collect the new cofaces vab
    //    that the coface loop of ab would have handled (they are reduced in step 6, after the loops of va and vb).
    struct NewCoface { int32_t s; double g; };
    std::vector<NewCoface> newCofaces;
    for(int32_t a = 0; a < k; a++){
        const double da = dv[a];
        if(da > ownedMax[a]) continue;
        for(size_t t = 0; t < ownedSlots[a].size(); t++){
            const OwnedSlot o = ownedSlots[a][t];
            const int32_t b = o.q;
            if(b >= k) continue;                 // an edge of v
            const double len = o.len, db = dv[b];
            if(obtuse(da, db, len)){             // v is in the diametral ball of ab
                const int32_t s = o.s, e = slotEdge[s];
                if(slotIsBar[s] && edges[e].edgeInfo1 != PASSENGER && !(deathTimes[s] == len)){
                    noOfNewlyCrowded++;
                    reduceTriangle(e, edgeIndices[pairIndex(a, v)], edgeIndices[pairIndex(b, v)], len);
                }
                continue;
            }
            const double cov = o.cov;
            if(!(da <= cov && db <= cov)) continue;
            if(obtuse(len, da, db) || obtuse(len, db, da)) continue;
            const double g = circumDiamSq(len, da, db);
            if(g > cov) continue;
            newCofaces.push_back({o.s, g});
        }
    }

    // 5. Coface loops of the new edges and of the removed tree edges. For a new edge av, remember the final
    //    zero-out threshold of its loop: the loop has reduced (or validly skipped) every coface vab up to it.
    for(int32_t a = 0; a < k; a++) handledV[a] = -INFINITY;
    for(int32_t e : loopJobs){
        const double h = runLoop(e, -INFINITY);
        if(edges[e].points.second == v) handledV[edges[e].points.first] = h;
    }

    // 6. The new cofaces vab of old edges ab. If the loop of va or vb reached grade g with its edge still nonzero,
    //    it has handled vab. Otherwise va and vb are zero at g, so vab kills ab at g if ab is not yet zero then.
    //    The zero-out time of ab decreases as points are added, so compare with its current value and lower the
    //    cover to it: all cofaces of ab of grade <= that value have now been handled (a later resumed loop starts
    //    from there).
    for(const NewCoface& c : newCofaces){
        const int32_t s = c.s, e = slotEdge[s];
        const phat::index a = edges[e].points.first, b = edges[e].points.second;
        if(c.g <= handledV[a] || c.g <= handledV[b]) continue;
        const phat::index ea = edgeIndices[pairIndex(a, v)];
        const phat::index eb = edgeIndices[pairIndex(b, v)];
        const double z = threshForZeroingOut(e);
        if(z < slotCover[s]) putCover(s, z);
        if(c.g > slotCover[s]) continue;
        noOfNewCofaces++;
        reduceTriangle(e, ea, eb, c.g);
    }

    // 7. Edges that crossed the cut of a removed tree edge r and are shorter than Z_r may have to resume
    //    their coface loops (their zero-out time may have increased).
    std::vector<std::vector<int32_t>> crossingBars(removed.size());
    for(size_t t = 0; t < removed.size(); t++){
        const int32_t r = removed[t];
        double Zr = threshForZeroingOut(r);
        for(phat::index e = r + 1; e < noOfPairs; e++){
            edge& E = edges[e];
            const double len = E.distance();
            if(!(len < Zr)) break;
            const int32_t a = E.points.first, b = E.points.second;
            if(b >= k) continue;                 // not present, or an edge of v
            if(side[t][a] == side[t][b]) continue;
            if(E.slot >= 0 && slotIsBar[E.slot]) crossingBars[t].push_back((int32_t)e);
            const double cov = coverOf(e);
            const double Ze = threshForZeroingOut(e);
            if(Ze > std::max(cov, len)){
                noOfResumed++;
                runLoop(e, cov);
                Zr = threshForZeroingOut(r);
            }
        }
    }
    // The vertical map (generators: fundamental cycles of the bar edges w.r.t. the MST of the slice).
    // An old bar edge e becomes e + sum of the removed r whose cut it crosses; only those with |e|^2 < Z_r matter.
    if(mapsOut.is_open()){
        for(size_t t = 0; t < removed.size(); t++){
            const int32_t r = removed[t];
            const double Zr = threshForZeroingOut(r);
            std::vector<int32_t> mapped;
            for(int32_t e : crossingBars[t]) if(edges[e].distance() < Zr) mapped.push_back(e);
            mapsOut << "map " << currentSlice << " " << originalIndex[v] << " "
                    << originalIndex[edges[r].points.first] << " " << originalIndex[edges[r].points.second] << " "
                    << edges[r].distance() << " " << Zr << " " << mapped.size();
            for(int32_t e : mapped)
                mapsOut << " " << originalIndex[edges[e].points.first] << " " << originalIndex[edges[e].points.second];
            mapsOut << "\n";
        }
    }
    tree.swap(newTree);
}

////////////////////////////////////////////
////              Output                 ////
////////////////////////////////////////////

void emitSlice(std::ostream& out, int64_t sliceNo, double t){
    out << "slice " << sliceNo << " t " << t << " points " << present << "\n";
    std::sort(dirtySlots.begin(), dirtySlots.end());
    for(int32_t s : dirtySlots){
        slotDirty[s] = 0;
        const double b = slotLen[s], d = deathTimes[s];
        const bool exists = (d < 0) || (d > b);
        if(!exists && std::isnan(lastReported[s])) continue;
        if(d == lastReported[s]) continue;
        const edge& E = edges[slotEdge[s]];
        out << b << " ";
        if(d < 0) out << "inf"; else out << d;
        out << " " << originalIndex[E.points.first] << " " << originalIndex[E.points.second] << "\n";
        lastReported[s] = d;
    }
    dirtySlots.clear();
}

////////////////////////////////////////////
////   Export for minimal presentations  ////
////////////////////////////////////////////

inline void putNum(std::string& buf, double x){
    char tmp[32];
    const auto r = std::to_chars(tmp, tmp + sizeof(tmp), x);   // shortest form that reads back as x
    buf.append(tmp, r.ptr);
}
inline void putInt(std::string& buf, int64_t x){
    char tmp[24];
    const auto r = std::to_chars(tmp, tmp + sizeof(tmp), x);
    buf.append(tmp, r.ptr);
}

// Writes a sub-bifiltration X of the codensity x Čech bifiltration whose H1 is isomorphic to the module computed
// here, as a chain complex (triangles -> edges -> vertices) in scc2020 format with 2 parameters: codensity and
// squared Čech diameter. Every simplex is at its own bigrade. Vertices are the input points, in input order.
// X has all vertices, the edges E_X and the triangles T_X:
//   - E_X: the edges that were ever in the spanning tree, the bar edges, and the edges of the triangles in T_X;
//   - T_X: the triangles whose reduction changed something, and the witness triangle abm (at grade |ab|^2) of every
//     edge ab of E_X that is crowded when it appears or leaves the spanning tree (m: the witness computemu found).
// Why H1(X) is the module: X is a subcomplex at every bigrade (t, s), so it suffices that H1(X_{t,s}) -> H1(K_{t,s})
// is onto and that dim H1(X_{t,s}) <= dim H1(K_{t,s}), the number of bars of slice t alive at s.
//   - Onto: an edge ab of K outside E_X was crowded when it appeared, so ab = am + mb + d(abm) with m present,
//     abm at |ab|^2 and am, mb shorter. By induction on length, every cycle of K_{t,s} is homologous to one in X_{t,s}.
//   - Dimension: every relation the algorithm stores says that an edge equals its representation, up to edges of
//     the MST of the whole cloud, plus the boundary of triangles in T_X (a reduction that creates a pivot or swaps
//     deaths has its triangle in T_X; expanding a crowded edge uses its witness triangle; everything else composes
//     stored relations). So every cycle of X_{t,s} is homologous in X_{t,s} to a combination of spanning-tree edges
//     and alive bar edges, which is determined by its bar-edge coefficients.
// Skipped triangles and reductions that changed nothing are not needed: no stored relation uses them.
// mpfree turns the file into a minimal presentation.
void writeScc(std::ostream& out, const std::vector<double>& f){
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint8_t> inS(noOfPairs, 0);
    std::vector<int32_t> todo;
    auto add = [&](phat::index e){ if(!inS[e]){ inS[e] = 1; todo.push_back((int32_t)e); } };
    std::sort(everTree.begin(), everTree.end());
    everTree.erase(std::unique(everTree.begin(), everTree.end()), everTree.end());
    std::sort(removedWitness.begin(), removedWitness.end());
    for(int32_t e : everTree) add(e);
    size_t nBars = 0;
    for(size_t s = 0; s < slotEdge.size(); s++) if(slotIsBar[s]){ add(slotEdge[s]); nBars++; }
    const size_t nChangedRecords = changedTris.size();
    for(size_t t = 0; t < nChangedRecords; t++){
        const TriRec T = changedTris[t];
        add(edgeIndices[pairIndex(T.a, T.b)]);
        add(edgeIndices[pairIndex(T.a, T.c)]);
        add(edgeIndices[pairIndex(T.b, T.c)]);
    }
    // Closure: the witness triangle of every crowded edge of E_X; its other two edges join E_X.
    while(!todo.empty()){
        const int32_t e = todo.back();
        todo.pop_back();
        const phat::index a = edges[e].points.first, b = edges[e].points.second;
        int32_t m = -1;
        if(std::binary_search(everTree.begin(), everTree.end(), e)){
            const auto it = std::lower_bound(removedWitness.begin(), removedWitness.end(), std::make_pair(e, (int32_t)-1));
            if(it != removedWitness.end() && it->first == e) m = it->second;
        }
        else m = witnessAmong(a, b, (int32_t)b + 1);   // as computemu found it when b was inserted
        if(m < 0) continue;
        recordTriangle(a, b, m, edges[e].distance());
        add(edgeIndices[pairIndex(a, m)]);
        add(edgeIndices[pairIndex(b, m)]);
    }
    const size_t nWitnessRecords = changedTris.size() - nChangedRecords;

    // Each triangle once (a triangle can be reduced in several slices, and be a witness triangle too).
    std::sort(changedTris.begin(), changedTris.end(), [](const TriRec& x, const TriRec& y){
        if(x.a != y.a) return x.a < y.a;
        if(x.b != y.b) return x.b < y.b;
        if(x.c != y.c) return x.c < y.c;
        return x.g < y.g;
    });
    size_t nTris = 0, gradeConflicts = 0;
    for(size_t t = 0; t < changedTris.size(); t++){
        const TriRec& T = changedTris[t];
        if(nTris > 0){
            const TriRec& P = changedTris[nTris - 1];
            if(P.a == T.a && P.b == T.b && P.c == T.c){
                if(P.g != T.g) gradeConflicts++;
                continue;
            }
        }
        changedTris[nTris++] = T;
    }
    changedTris.resize(nTris);

    std::vector<int32_t> sEdges;   // sorted by edge index
    for(phat::index e = 0; e < noOfPairs; e++) if(inS[e]) sEdges.push_back((int32_t)e);
    std::vector<uint8_t>().swap(inS);
    auto edgePos = [&](phat::index x, phat::index y) -> int64_t {
        return std::lower_bound(sEdges.begin(), sEdges.end(), edgeIndices[pairIndex(x, y)]) - sEdges.begin();
    };
    auto fOf = [&](phat::index p){ return f[originalIndex[p]]; };

    std::string buf;
    auto flushIfFull = [&](){ if(buf.size() > (1u << 20)){ out.write(buf.data(), (std::streamsize)buf.size()); buf.clear(); } };
    buf += "scc2020\n2\n";
    putInt(buf, (int64_t)changedTris.size()); buf += ' ';
    putInt(buf, (int64_t)sEdges.size()); buf += ' ';
    putInt(buf, noOfPoints); buf += '\n';
    for(const TriRec& T : changedTris){
        putNum(buf, std::max(fOf(T.a), std::max(fOf(T.b), fOf(T.c)))); buf += ' ';
        putNum(buf, T.g); buf += " ;";
        int64_t pos[3] = {edgePos(T.a, T.b), edgePos(T.a, T.c), edgePos(T.b, T.c)};
        std::sort(pos, pos + 3);
        for(int64_t p : pos){ buf += ' '; putInt(buf, p); }
        buf += '\n';
        flushIfFull();
    }
    for(int32_t e : sEdges){
        const phat::index a = edges[e].points.first, b = edges[e].points.second;
        putNum(buf, std::max(fOf(a), fOf(b))); buf += ' ';
        putNum(buf, edges[e].distance()); buf += " ; ";
        putInt(buf, std::min(originalIndex[a], originalIndex[b])); buf += ' ';
        putInt(buf, std::max(originalIndex[a], originalIndex[b])); buf += '\n';
        flushIfFull();
    }
    for(int32_t i = 0; i < noOfPoints; i++){
        putNum(buf, f[i]); buf += " 0 ;\n";
        flushIfFull();
    }
    out.write(buf.data(), (std::streamsize)buf.size());
    out.flush();
    if(!out) std::cerr << "Error: writing the scc2020 output failed\n";
    std::cerr << "scc export: " << noOfPoints << " vertices, " << sEdges.size() << " edges (" << everTree.size()
              << " ever in the spanning tree, " << nBars << " bar edges), " << changedTris.size() << " triangles (from "
              << nChangedRecords << " reductions that changed something and " << nWitnessRecords
              << " witness triangles); " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " seconds\n";
    if(gradeConflicts) std::cerr << "WARNING: " << gradeConflicts << " triangles were recorded with different grades\n";
}

void usage(const char* prog){
    std::cerr << "Usage: " << prog << " [options] <input> [output]\n"
              << "  H1 of the codensity x Čech bifiltration of a point cloud: a small sub-bifiltration with the same H1,\n"
              << "  in scc2020 format (input for mpfree), and optionally the H1 barcodes of all codensity slices.\n"
              << "Codensity f (choose one; default --percentile 0.1):\n"
              << "  --percentile P    f(p) = -sum_{q != p} exp(-|p-q|^2/sigma^2), sigma = P-th percentile of the\n"
              << "                    nonzero pairwise distances (as in Alonso-Kerber-Lam-Lesnick)\n"
              << "  --sigma S         the same with a given sigma\n"
              << "  --knn K           f(p) = squared distance from p to its K-th nearest neighbour\n"
              << "  --function FILE   f read from FILE, one value per line, in input order\n"
              << "Other outputs:\n"
              << "  --history FILE    write the bar history: the H1 barcodes of all slices (see the top of\n"
              << "                    velocech_density.cpp)\n"
              << "  --codensity FILE  write 'index codensity rank' for every input point\n"
              << "  --maps FILE       write the vertical-map corrections between consecutive slices\n"
              << "  --no-scc          do not record or write the scc2020 output\n"
              << "input: as for velocech (ascii: the dimension on the first line, then one point per line).\n"
              << "output: the sub-bifiltration in scc2020 format; standard output if omitted.\n";
    std::exit(1);
}

int main(int argc, char** argv) {
    std::string inputFile, outputFile, functionFile, codensityFile, mapsFile, historyFile;
    double percentile = 0.1, sigma = -1;
    int knn = -1;
    bool noScc = false;
    std::vector<std::string> positional;
    for(int i = 1; i < argc; i++){
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if(i + 1 >= argc) usage(argv[0]); return argv[++i]; };
        if(a == "-h" || a == "--help") usage(argv[0]);
        else if(a == "--percentile") percentile = std::stod(next());
        else if(a == "--sigma") sigma = std::stod(next());
        else if(a == "--knn") knn = std::stoi(next());
        else if(a == "--function") functionFile = next();
        else if(a == "--codensity") codensityFile = next();
        else if(a == "--maps") mapsFile = next();
        else if(a == "--history") historyFile = next();
        else if(a == "--no-scc") noScc = true;
        else if(a.size() > 1 && a[0] == '-'){ std::cerr << "Unknown option " << a << "\n"; usage(argv[0]); }
        else positional.push_back(a);
    }
    if(positional.empty() || positional.size() > 2) usage(argv[0]);
    inputFile = positional[0];
    if(positional.size() == 2) outputFile = positional[1];
    if(noScc && !outputFile.empty()){ std::cerr << "Error: --no-scc, but an output file for the scc2020 output was given\n"; return 1; }

    // Open the outputs now, so that a bad path fails before the computation rather than after it.
    std::ofstream sccFileStream, historyFileStream;
    if(!noScc && !outputFile.empty()){
        sccFileStream.open(outputFile, std::ios::binary);
        if(!sccFileStream.is_open()){ std::cerr << "Error: could not open '" << outputFile << "' for writing\n"; return 1; }
    }
#ifdef _WIN32
    if(!noScc && outputFile.empty()) _setmode(_fileno(stdout), _O_BINARY);
#endif
    std::ostream& sccOut = outputFile.empty() ? std::cout : sccFileStream;
    if(!historyFile.empty()){
        historyFileStream.open(historyFile);
        if(!historyFileStream.is_open()){ std::cerr << "Error: could not open '" << historyFile << "' for writing\n"; return 1; }
    }
    std::ostream nullStream(nullptr);   // writes to it do nothing
    std::ostream& out = historyFile.empty() ? nullStream : historyFileStream;

    std::vector<std::vector<double>> pointCloud;
    if(!load_ascii(inputFile, pointCloud, dim)) return 1;
    if(pointCloud.size() < 2 || pointCloud.size() > 65535){
        std::cerr << "Error: need between 2 and 65535 points, got " << pointCloud.size() << "\n";
        return 1;
    }
    noOfPoints = (int32_t)pointCloud.size();
    noOfPairs = (phat::index)noOfPoints*(noOfPoints-1)/2;
    if(knn >= 0 && (knn < 1 || knn >= noOfPoints)){ std::cerr << "Error: --knn needs 1 <= K < number of points\n"; return 1; }
    std::cerr << noOfPoints << " points in dimension " << dim << "\n";
    auto start = std::chrono::steady_clock::now();

    // Distances in input order, then the codensity.
    coords.resize((size_t)noOfPoints*dim);
    for(int a=0; a<noOfPoints; a++) for(int l=0; l<dim; l++) coords[(size_t)a*dim+l] = pointCloud[a][l];
    allSortedDistances();
    std::vector<double> f(noOfPoints, 0.0);
    std::string fDescription;
    if(!functionFile.empty()){
        std::ifstream in(functionFile);
        for(int a = 0; a < noOfPoints; a++){
            if(!(in >> f[a])){ std::cerr << "Error: could not read " << noOfPoints << " values from " << functionFile << "\n"; return 1; }
        }
        fDescription = "read from " + functionFile;
    }
    else if(knn > 0){
        nborsSortedByDist = sortedDistancesFromEachPoint();
        for(int a = 0; a < noOfPoints; a++) f[a] = sqDist(a, nborsSortedByDist[a][knn - 1]);
        fDescription = "squared distance to the " + std::to_string(knn) + "-th nearest neighbour";
    }
    else{
        double sigma2;
        if(sigma > 0) sigma2 = sigma*sigma;
        else{
            phat::index z = 0;
            while(z < noOfPairs && sortKey(edges[z]) == 0) z++;
            if(z == noOfPairs){ std::cerr << "Error: all points coincide\n"; return 1; }
            const phat::index pos = z + (phat::index)std::llround(percentile/100.0*(double)(noOfPairs - 1 - z));
            sigma2 = sortKey(edges[std::min(pos, noOfPairs - 1)]);
        }
        for(phat::index e = 0; e < noOfPairs; e++){
            const double w = std::exp(-sortKey(edges[e])/sigma2);
            f[edges[e].points.first] -= w;
            f[edges[e].points.second] -= w;
        }
        std::ostringstream ss; ss << std::setprecision(17) << "-sum_q exp(-|p-q|^2/sigma^2), sigma^2 = " << sigma2;
        fDescription = ss.str();
    }

    // Number the points by increasing codensity (ties: input order), and renumber everything accordingly.
    originalIndex.resize(noOfPoints);
    std::iota(originalIndex.begin(), originalIndex.end(), 0);
    std::stable_sort(originalIndex.begin(), originalIndex.end(), [&](int32_t x, int32_t y){ return f[x] < f[y]; });
    std::vector<int32_t> rank(noOfPoints);
    for(int r = 0; r < noOfPoints; r++) rank[originalIndex[r]] = r;
    for(int r = 0; r < noOfPoints; r++) for(int l=0; l<dim; l++) coords[(size_t)r*dim+l] = pointCloud[originalIndex[r]][l];
    std::vector<std::vector<double>>().swap(pointCloud);
    witnessOf.assign((size_t)noOfPoints*noOfPoints, NO_WITNESS);
    if(dim >= 16 && (double)noOfPoints*noOfPoints*sizeof(double) <= 1.5e9){
        distMatrix.resize((size_t)noOfPoints*noOfPoints);
        #pragma omp parallel for schedule(dynamic, 16)
        for(phat::index a = 0; a < noOfPoints; a++)
            for(phat::index b = 0; b < noOfPoints; b++) distMatrix[a*noOfPoints + b] = a == b ? 0.0 : sqDistCoords(a, b);
        distStride = noOfPoints;
    }
    #pragma omp parallel for
    for(phat::index e = 0; e < noOfPairs; e++){
        const uint16_t a = (uint16_t)rank[edges[e].points.first], b = (uint16_t)rank[edges[e].points.second];
        edges[e].points = {std::min(a, b), std::max(a, b)};
        edges[e].edgeInfo1 = ABSENT;
        edges[e].edgeInfo2 = 0;
        edges[e].slot = -1;
    }
    computeEdgeIndices();
    nborsSortedByDist = sortedDistancesFromEachPoint();
    if(!codensityFile.empty()){
        std::ofstream out(codensityFile);
        out << std::setprecision(std::numeric_limits<double>::max_digits10);
        for(int a = 0; a < noOfPoints; a++) out << a << " " << f[a] << " " << rank[a] << "\n";
    }

    // MST of the whole cloud (Kruskal in the edge order).
    ufParent.resize(noOfPoints);
    std::iota(ufParent.begin(), ufParent.end(), 0);
    for(phat::index e = 0; e < noOfPairs && (int32_t)fullTree.size() < noOfPoints - 1; e++){
        const int32_t x = ufFind(edges[e].points.first), y = ufFind(edges[e].points.second);
        if(x != y){ ufParent[x] = y; fullTree.push_back((int32_t)e); }
    }
    std::sort(fullTree.begin(), fullTree.end());

    tempCol.init(noOfPairs);
    exhCol.init(noOfPairs);
    bitColumnSingleEdge.init(noOfPairs);
    bitColumnpqr.init(noOfPairs);
    dv.resize(noOfPoints);
    handledV.resize(noOfPoints);
    ownedSlots.resize(noOfPoints);
    ownedMax.assign(noOfPoints, -INFINITY);
    std::cerr << "Time for distances and codensity: "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " seconds\n";

    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    out << "# velocech_density bar history. Codensity: " << fDescription << "\n";
    out << "# slice <j> t <codensity> points <n>, then lines <birth^2> <death^2> <a> <b> for bars that are new or changed\n";
    if(!mapsFile.empty()){
        mapsOut.open(mapsFile);
        mapsOut << std::setprecision(std::numeric_limits<double>::max_digits10);
        mapsOut << "# map <slice> <inserted point> <r_a> <r_b> <|r|^2> <Z_r> <m> <e1_a> <e1_b> ... <em_a> <em_b>\n";
        mapsOut << "# Inserting the point removed the tree edge r. In the generator basis of fundamental cycles,\n";
        mapsOut << "# each listed old bar edge e maps to e + r (all other old bar edges map to themselves).\n";
    }

    exportScc = !noScc;
    auto start2 = std::chrono::steady_clock::now();
    for(int32_t v = 0; v < noOfPoints; v++){
        insertPoint(v);
        if(v == noOfPoints - 1 || f[originalIndex[v + 1]] != f[originalIndex[v]]){
            emitSlice(out, currentSlice, f[originalIndex[v]]);
            currentSlice++;
        }
    }
    std::cerr << "Time for all slices: "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start2).count() << " seconds\n";
    std::cerr << "Slices: " << currentSlice << ", bars: " << std::count(slotIsBar.begin(), slotIsBar.end(), 1)
              << ", removed tree edges: " << noOfRemoved << ", newly crowded edges: " << noOfNewlyCrowded << "\n";
    std::cerr << "Coface loops: " << noOfLoops << " (resumed: " << noOfResumed << "), cofaces reduced: " << noOfReduced
              << " + " << noOfNewCofaces << " new cofaces of old edges, skipped: " << noOfSkipped << " ("
              << noOfWitnessSkipped << " by the witness skip)\n";
    if(passengerAnomalies) std::cerr << "WARNING: " << passengerAnomalies << " passenger anomalies (please report)\n";
    if(exportScc) writeScc(sccOut, f);
    return 0;
}
