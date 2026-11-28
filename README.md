# velocech

Computes the H1 persistence barcode of the Čech filtration of a finite point cloud in Euclidean space. The filtration value of an edge or triangle is the diameter of its minimal enclosing ball.

## Building

Requires a C++17 compiler. With GCC:

```
g++ -O3 -fopenmp velocech.cpp -o velocech
```

`-fopenmp` is optional. It parallelizes computing and sorting the pairwise distances, and uses `<parallel/algorithm>` from GCC's standard library (libstdc++). If your compiler does not use libstdc++ (for example Apple Clang on macOS), leave out `-fopenmp`. Adding `-march=native` may make it a little faster. On Windows with MinGW, adding `-static` avoids crashes from loading a different version of the GCC runtime DLLs than the one the program was built with.

## Usage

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

**Output:** one H1 bar per line, `birth death`, written with full double precision. Birth and death are diameters, not radii. Some other software reports squared radii instead: for example, a value v from GUDHI's `DelaunayCechComplex` corresponds to 2√v here. A bar that never dies has death `inf`. Bars of length zero are not written. If no output file is given, the bars are written to standard output. For the example above:

```
1.0511898020814319 1.3239828214831415
1.3086252328302401 1.3234120566665968
```

Timing information and the number of skipped and reduced triangles are written to standard error.

## Limits

- For `velocech_for_testing.cpp`, the points should be in general position. For non-generic input the barcode can be wrong: for the four corners of a square, the program gives three bars that never die instead of one bar from 1 to √2. Adding a tiny random perturbation to the coordinates avoids this. If no point moves more than ε, the barcode changes by at most 2ε in bottleneck distance. In `velocech.cpp`, safeguards are implemented to handle non-generic input.
- At most 65,536 points.
- Memory grows quadratically with the number of points: about 25 bytes per pair of points. That is about 1.2 GB for 10,000 points and about 54 GB for 65,536 points.

## Files

- `velocech.cpp`: the program.
- `velocech_for_testing.cpp`: the version used for testing in the paper (modulo comments). It differs from `velocech.cpp` in two ways: it computes the circumdiameter of a triangle with the direct formula, which is less accurate for thin triangles, and it does not handle input that is not in general position. For points in general position, the barcodes agree up to rounding.
- `inputs.h`: reading the point cloud and writing the barcode.
- `phat_helper_functions.h`: the column data structure, modified from PHAT (Persistent Homology Algorithm Toolbox), Copyright 2013 IST Austria, licensed under the GNU Lesser General Public License v3 or later. The changes are listed at the top of the file.

## License

`velocech.cpp`, `velocech_for_testing.cpp` and `inputs.h` are under the MIT License (see `LICENSE`). `phat_helper_functions.h` is under the GNU Lesser General Public License v3 or later (see `licenses/COPYING.LESSER`, and `licenses/COPYING` for the GNU General Public License v3, which it builds on).
