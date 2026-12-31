#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char **argv) {
  try {
    if (argc != 4) throw std::invalid_argument("Expected PTX HEADER SYMBOL");
    std::ifstream in(argv[1], std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open PTX input");
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "#pragma once\ninline constexpr char " << argv[3] << "[] = R\"SKYRAY(" << in.rdbuf() << ")SKYRAY\";\n";
    out.close();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
