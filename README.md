# velocech

Computes the H1 persistence barcode of the Čech filtration of a finite point cloud in Euclidean space. The filtration value of an edge or triangle is the diameter of its minimal enclosing ball.

The repository contains four programs:

- `velocech` computes this barcode for the whole point cloud.
- `velocech_density` computes the two-parameter persistence module H1 of the codensity × Čech bifiltration, as a small chain complex that mpfree turns into a minimal presentation. It can also write the barcode of every codensity slice: for each value t of a codensity function (low values = dense), the barcode of the points whose codensity is at most t. Instead of running velocech once per slice, it inserts the points one at a time, in order of increasing codensity, and updates velocech's computation.
- `velocech_all_degrees` computes the barcodes in all degrees 0, 1, ..., K. Degrees 0 and 1 use velocech's code, and degrees 2 and higher use the same algorithm, generalized to higher-dimensional simplices.
- `velocech_p` computes velocech's barcode with coefficients in Z/p, for a prime p, instead of Z/2.

`velocech`, `velocech_density` and `velocech_p` also handle input that is not in general position, such as the four corners of a square. `velocech_all_degrees` only handles non-general position input in degree at most 1.

## Building

Requires a C++17 compiler. With GCC:

```
g++ -O3 -fopenmp velocech.cpp -o velocech
g++ -O3 -fopenmp velocech_density.cpp -o velocech_density
g++ -O3 -fopenmp velocech_all_degrees.cpp -o velocech_all_degrees
g++ -O3 -fopenmp velocech_p.cpp -o velocech_p
```

`-fopenmp` is optional. It parallelizes computing and sorting the pairwise distances, and uses `<parallel/algorithm>` from GCC's standard library (libstdc++). If your compiler does not use libstdc++ (for example Apple Clang on macOS), leave out `-fopenmp`. Adding `-march=native` may make it a little faster (but may change the last digit of output values). On Windows with MinGW, adding `-static` avoids crashes from loading a different version of the GCC runtime DLLs than the one the program was built with.

`velocech_density` writes numbers with `std::to_chars`, which needs GCC 11 or later (or another standard library that supports `std::to_chars` for floating-point numbers).

## Usage: velocech

```
velocech <input_file> [output_file]
```

**Input:** an ascii file. The first line is the ambient dimension `d`; every following line is one point, given by `d` coordinates separated by spaces, tabs or commas. Empty lines and lines starting with `#` are ignored. For example, four points in the plane:

```
2
0 0
1 0.05
0.1 1
1.05 1.1
```

**Output:** one H1 bar per line, `birth death`, written with full double precision. Birth and death are squared diameters, not squared radii. Some other software reports squared radii instead: for example, a value v from GUDHI's `DelaunayCechComplex` corresponds to 4v here. A bar that never dies has death `inf`. Bars of length zero are not written. If no output file is given, the bars are written to standard output. For the example above:

```
1.105 1.7529305115824603
1.7124999999999999 1.7514194717305118
```

Timing information and the number of skipped and reduced triangles are written to standard error.

## Usage: velocech_density

```
velocech_density [options] <input_file> [output_file]
```

**Input:** the same as for velocech.

**Codensity.** Choose one of the following (the default is `--percentile 0.1`):

- `--percentile P`: f(p) = −Σ_{q≠p} exp(−‖p − q‖²/σ²), where σ is the P-th percentile of the nonzero pairwise distances. With P = 0.1 this is the codensity used in the experiments of Alonso, Kerber, Lam and Lesnick, "Delaunay Bifiltrations of Functions on Point Clouds" (SODA 2024).
- `--sigma S`: the same function with a given σ.
- `--knn K`: f(p) = the squared distance from p to its K-th nearest neighbour.
- `--function FILE`: f read from FILE, one value per line, in the order of the input points.

There is one slice for each distinct value t of f: the points p with f(p) ≤ t. Points with the same value enter together.

**Output:** a sub-bifiltration of the codensity × Čech bifiltration with the same H1, in scc2020 format. It has all the vertices but only a few of the edges and triangles, and every simplex is at its own bigrade: the largest codensity of its vertices, and its squared Čech diameter. [mpfree](https://bitbucket.org/mkerber/mpfree) turns it into a minimal presentation of the two-parameter module: `mpfree output.scc presentation.scc`. mpfree prints a warning that the grades of the vertices are ignored; they do not matter for H1. On the test clouds, the barcodes of the minimal presentation matched those of the bar history (below) in every slice that was checked. If no output file is given, the output is written to standard output.

The format is

```
scc2020
2
<number of triangles> <number of edges> <number of vertices>
<codensity> <squared diameter> ; <e1> <e2> <e3>      one line per triangle: the positions of its edges in the edge block
<codensity> <squared diameter> ; <a> <b>             one line per edge: its endpoints (0-based indices in the input)
<codensity> 0 ;                                      one line per vertex, in input order
```

Numbers are written in the shortest form that reads back as the same double. For the example above, with the default codensity:

```
scc2020
2
2 5 4
-0.7451123745570531 1.7529305115824603 ; 0 3 4
-0.7432477784301602 1.7514194717305118 ; 1 2 4
-0.7451123745570531 0.9125000000000001 ; 2 3
-0.7432477784301602 1.0025 ; 0 1
-0.7432477784301602 1.01 ; 0 2
-0.7451123745570531 1.105 ; 1 3
-0.7843314552512424 1.7125 ; 1 2
-0.7432477784301602 0 ;
-0.7843314552512424 0 ;
-0.851570973573175 0 ;
-0.7451123745570531 0 ;
```

**Bar history (`--history FILE`):** the barcodes of all slices. Lines starting with `#` are comments. Each slice starts with a line

```
slice <j> t <codensity value> points <number of points in the slice>
```

followed by one line `birth death a b` for every bar that is new, or whose death has changed, since the previous slice. Birth and death are squared diameters, as in velocech's output. `a` and `b` are the endpoints (0-based indices in the input) of the edge that carries the bar. The barcode of slice j consists of the last line for each edge at or before slice j, leaving out the lines with death equal to birth: those are bars that have become zero-length because a new point landed in the diametral ball of their edge. The barcode of each slice is exactly what velocech outputs for the points of that slice.

For the example above:

```
# velocech_density bar history. Codensity: -sum_q exp(-|p-q|^2/sigma^2), sigma^2 = 0.91250000000000009
# slice <j> t <codensity> points <n>, then lines <birth^2> <death^2> <a> <b> for bars that are new or changed
slice 0 t -0.85157097357317502 points 1
slice 1 t -0.78433145525124237 points 2
slice 2 t -0.74511237455705315 points 3
1.7124999999999999 1.7529305115824603 2 1
slice 3 t -0.74324777843016021 points 4
1.7124999999999999 1.7514194717305118 2 1
1.105 1.7529305115824603 1 3
```

The points enter in the order 2, 1, 3, 0. The triangle of points 2, 1 and 3 has one bar, carried by the edge between points 2 and 1. When point 0 enters, that bar dies earlier, and a new bar appears on the edge between points 1 and 3. The last slice is the whole cloud, with velocech's barcode.

To rebuild the barcodes of all slices, in Python:

```python
import math
cur, slices, started = {}, [], False
for line in open('history.txt'):
    if line.startswith('#'): continue
    w = line.split()
    if w[0] == 'slice':
        if started: slices.append(dict(cur))   # the state at the end of the previous slice
        started = True
        continue
    cur[(int(w[2]), int(w[3]))] = (float(w[0]), math.inf if w[1] == 'inf' else float(w[1]))
slices.append(dict(cur))
barcodes = [sorted(bar for bar in s.values() if bar[1] != bar[0]) for s in slices]
```

**Other outputs:**

- `--codensity FILE`: one line `index codensity rank` per input point, where `rank` is the point's 0-based position in the insertion order.
- `--maps FILE`: the maps between the H1 of consecutive slices. In velocech's presentation of a slice, each bar edge e stands for the class of its fundamental cycle: e plus the path between its endpoints in the minimum spanning tree of the slice. When an inserted point removes an edge r from the spanning tree, the map to the new slice sends e to e + r for every old bar edge e whose tree path went through r, and fixes all other generators. The file has one line per removed tree edge:

  ```
  map <slice> <inserted point> <r_a> <r_b> <|r|²> <Z_r> <m> <e1_a> <e1_b> ... <em_a> <em_b>
  ```

  Here `<slice>` is the new slice, Z_r is the squared diameter at which the class of r dies in the new slice, and e1, ..., em are the old bar edges that map to e + r. Only edges with |e|² < Z_r are listed; for the others the correction is zero. When several points have the same codensity, the map between the two slices is the composition of these maps, in the order of the lines. This generator basis is not a barcode basis: when a bar dies, its class becomes a combination of older classes, not zero, so matrices between barcodes need an extra change of basis. For the example above, the line `map 3 0 1 3 1.105 1.7529305115824603 1 2 1` says that inserting point 0 removed the tree edge between points 1 and 3, and the bar edge between points 2 and 1 now maps to (2, 1) + (1, 3).
- `--no-scc`: do not record or write the scc2020 output, for runs that only need the other outputs. Recording it takes some memory and time: on 2000 points on a 19-sphere in ℝ²⁰, writing it took 7 seconds on top of a 55-second run.

Timing information and counts (coface loops, reduced and skipped triangles) are written to standard error.

Like velocech, `velocech_density` handles input that is not in general position.

**Running time:** on test clouds of 2000 points in ℝ¹⁰ and ℝ²⁰, computing all 2000 slices took about 2–3 times as long as one velocech run on the whole cloud. Running velocech once per slice would take hours on the same clouds. Low-dimensional clouds with large loops are the hard case: for 5000 points on a torus in ℝ³, it took about 13 times as long as one velocech run.

## Usage: velocech_all_degrees

```
velocech_all_degrees <input_file> [output_file] [--maxdim K] [--generic-h1]
```

**Input:** the same as for velocech.

**Output:** one bar per line, `degree birth death`. Birth and death are squared diameters, as in velocech's output. The bar of degree 0 that never dies has death `inf`. Bars of length zero are not written. If no output file is given, the bars are written to standard output. For the example above:

```
0 0 0.91250000000000009
0 0 1.0024999999999999
0 0 1.01
0 0 inf
1 1.105 1.7529305115824603
1 1.7124999999999999 1.7514194717305118
```

The bars of degree 1 are exactly those of velocech.

- `--maxdim K`: compute degrees 0 to K. The default is 2 and the maximum is 6. Degrees d and higher are zero for points in ℝ^d and are not computed.
- `--generic-h1`: compute degree 1 with the general code used for degrees 2 and higher, instead of velocech's. It is slower and only meant for testing.

Timing information, counts and warnings are written to standard error.

**Input that is not in general position:** degrees 0 and 1 handle it like velocech. Degrees 2 and higher assume general position, and can be wrong for exactly degenerate input, such as points on a lattice or cospherical points. The program detects such situations and then prints a warning that degrees 2 and higher may be wrong. Perturbing the points slightly (for example by 10⁻⁶ times the size of the cloud) avoids this, and by stability changes the barcode only slightly.

**Running time:** degrees 2 and higher go through all k-simplices, C(n, k+1) of them, so they are only practical for small clouds. Degree 2 took 5 seconds for 500 points on a torus in ℝ³ and 3 minutes for 1000 points. Degree 3 took 7 seconds for 120 points on a 3-sphere in ℝ⁴.

## Usage: velocech_p

```
velocech_p [--modulus p] [--generic] <input_file> [output_file]
```

**Input and output:** the same as for velocech.

- `--modulus p`: compute the barcode with coefficients in Z/p, for a prime p ≤ 65,521. The default is 2, which runs velocech's code, and then the output is identical to velocech's.
- `--generic`: use the general Z/p code even for p = 2. This is only meant for testing.

For most point clouds the barcode does not depend on p. It does when the homology has torsion, for example for points sampled from the real projective plane embedded in ℝ⁴. Like velocech, `velocech_p` handles input that is not in general position. For p > 2 it was about as fast as for p = 2 in ℝ³ and 10–50% slower in ℝ¹⁰ (2000 points); the size of p made no difference.

## Limits

- velocech: at most 65,536 points. Memory grows quadratically with the number of points: about 25 bytes per pair of points. That is about 1.2 GB for 10,000 points and about 54 GB for 65,536 points. In dimension 16 and higher, it also stores all pairwise distances (8 bytes per ordered pair of points) if they take at most 1.5 GB.
- velocech_density: at most 65,535 points. Memory is about 45–50 bytes per pair of points in the tests, for example 360 MB for 4000 points in ℝ³; extrapolated, about 2.3 GB for 10,000 points. Clouds with very many bars need more: 290 MB for 2000 points on a 19-sphere in ℝ²⁰, which has about a million bars. In dimension 16 and higher, it also stores all pairwise distances (8 bytes per ordered pair of points) if they take at most 1.5 GB.
- velocech_all_degrees: at most 65,536 points and degree 6. In practice the number of k-simplices is the limit (see its running time above). The runs above used at most 220 MB.
- velocech_p: at most 65,536 points. For p > 2, memory is about 35 bytes per pair of points, against 25 for p = 2.

## Files

- `velocech.cpp`: the program `velocech`.
- `velocech_density.cpp`: the program `velocech_density`.
- `velocech_all_degrees.cpp`: the program `velocech_all_degrees`.
- `velocech_p.cpp`: the program `velocech_p`.
- `inputs.h`: reading the point cloud and writing the barcode.
- `AI_statement.md`: how AI was used in developing this software.
- `phat_helper_functions.h`: the column data structure, modified from PHAT (Persistent Homology Algorithm Toolbox), Copyright 2013 IST Austria, licensed under the GNU Lesser General Public License v3 or later. The changes are listed at the top of the file.

## License

`velocech.cpp`, `velocech_density.cpp`, `velocech_all_degrees.cpp`, `velocech_p.cpp` and `inputs.h` are under the MIT License (see `LICENSE`). `phat_helper_functions.h` is under the GNU Lesser General Public License v3 or later (see `licenses/COPYING.LESSER`, and `licenses/COPYING` for the GNU General Public License v3, which it builds on).