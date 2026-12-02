#pragma once
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <utility>
#include <iostream>
#include <iomanip>
#include <limits>
#include <cstdlib>
#include <cstdint>
#include <cstring>

// Usage: program <input_file> [output_file]
// If output_file is omitted, the barcode is written to standard output.

inline void print_help_and_exit(const char* program_name) {
    std::cerr << "Usage: " << program_name << " <input_file> [output_file]\n"
              << "\n"
              << "input_file:  an ascii point cloud: the first line is the ambient dimension d;\n"
              << "             every following line is one point given by d coordinates,\n"
              << "             separated by spaces, tabs or commas.\n"
              << "             Empty lines and lines starting with '#' are ignored.\n"
              << "output_file: optional. Each line is one H1 bar 'birth death', where birth and death are\n"
              << "             squared diameters (not squared radii); a bar that never dies has death 'inf'.\n"
              << "             Bars of length zero are not written.\n"
              << "             If omitted, the bars are written to standard output.\n";
    std::exit(1);
}

inline void parse_command_line(int argc, char** argv, std::string& input_filename, std::string& output_filename) {
    if (argc < 2 || argc > 3) print_help_and_exit(argv[0]);
    const std::string first = argv[1];
    if (first == "-h" || first == "--help") print_help_and_exit(argv[0]);
    input_filename = first;
    output_filename = (argc == 3) ? argv[2] : "";
}

// Loads a point cloud from an ascii file (format described in print_help_and_exit).
// On success, points holds one vector of length ambient_dim per point.
// On failure, prints the reason to std::cerr and returns false.
inline bool load_ascii(const std::string& filename, std::vector<std::vector<double>>& points, int& ambient_dim) {
    std::ifstream input_stream(filename);
    if (!input_stream.is_open()) {
        std::cerr << "Error: could not open '" << filename << "'\n";
        return false;
    }

    points.clear();
    ambient_dim = 0;
    bool dim_read = false;
    std::string cur_line;
    long long line_no = 0;

    while (std::getline(input_stream, cur_line)) {
        line_no++;
        // Treat commas as whitespace, so csv files also work
        for (char& c : cur_line) if (c == ',') c = ' ';
        // Skip empty lines and comments
        const size_t first = cur_line.find_first_not_of(" \t\r\f\v");
        if (first == std::string::npos || cur_line[first] == '#') continue;

        std::stringstream ss(cur_line);

        // Read ambient dimension (first valid line)
        if (!dim_read) {
            std::string extra;
            if (!(ss >> ambient_dim) || ambient_dim <= 0 || (ss >> extra)) {
                std::cerr << "Error (line " << line_no << "): the first line must contain only the ambient dimension\n";
                return false;
            }
            dim_read = true;
            continue;
        }

        std::vector<double> point;
        point.reserve(ambient_dim);
        double value;
        while (ss >> value) point.push_back(value);
        if (!ss.eof()) {
            std::cerr << "Error (line " << line_no << "): could not read a number\n";
            return false;
        }
        if ((int)point.size() != ambient_dim) {
            std::cerr << "Error (line " << line_no << "): point has " << point.size()
                      << " coordinates, expected " << ambient_dim << "\n";
            return false;
        }
        points.push_back(std::move(point));
    }

    if (!dim_read) {
        std::cerr << "Error: '" << filename << "' contains no data\n";
        return false;
    }
    return true;
}

// Writes the barcode, one bar 'birth death' per line, with full double precision.
// Bars of length zero are skipped, and a bar that never died is written with death 'inf'.
// If filename is empty, writes to standard output.
inline bool write_barcode(const std::string& filename, const std::vector<std::pair<double, double>>& barcode) {
    std::ofstream file;
    if (!filename.empty()) {
        file.open(filename);
        if (!file.is_open()) {
            std::cerr << "Error: could not open '" << filename << "' for writing\n";
            return false;
        }
    }
    std::ostream& out = filename.empty() ? std::cout : file;
    out << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (const auto& [birth, death] : barcode) {
        if (death == birth) continue;
        if (death < birth) out << birth << " inf\n";   // deathTime is still -1: never killed
        else out << birth << " " << death << "\n";
    }
    return true;
}
