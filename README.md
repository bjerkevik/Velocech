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

**Output:** one H1 bar per line, `birth death`, written with full double precision. Birth and death are squared diameters, not squared radii. Some other software reports squared radii instead: for example, a value v from GUDHI's `DelaunayCechComplex` corresponds to 4v here. A bar that never dies has death `inf`. Bars of length zero are not written. If no output file is given, the bars are written to standard output. For the example above:

```
1.105 1.7529305115824603
1.7124999999999999 1.7514194717305118
```

Timing information and the number of skipped and reduced triangles are written to standard error.

## Limits

- At most 65,536 points.
- Memory grows quadratically with the number of points: about 25 bytes per pair of points. That is about 1.2 GB for 10,000 points and about 54 GB for 65,536 points.

## Files

- `velocech.cpp`: the program. It handles input that is not in general position, such as the four corners of a square.
- `inputs.h`: reading the point cloud and writing the barcode.
- `phat_helper_functions.h`: the column data structure, modified from PHAT (Persistent Homology Algorithm Toolbox), Copyright 2013 IST Austria, licensed under the GNU Lesser General Public License v3 or later. The changes are listed at the top of the file.

## License

`velocech.cpp` and `inputs.h` are under the MIT License (see `LICENSE`). `phat_helper_functions.h` is under the GNU Lesser General Public License v3 or later (see `licenses/COPYING.LESSER`, and `licenses/COPYING` for the GNU General Public License v3, which it builds on).
