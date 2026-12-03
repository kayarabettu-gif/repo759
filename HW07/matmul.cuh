#ifndef HW07_MATMUL_CUH
#define HW07_MATMUL_CUH

#include <cstddef>

void matmul_1(const int* A, const int* B, int* C, std::size_t n, unsigned int block_dim);
void matmul_2(const float* A, const float* B, float* C, std::size_t n, unsigned int block_dim);
void matmul_3(const double* A, const double* B, double* C, std::size_t n, unsigned int block_dim);

// C holds only the requested rows, starting at a tile boundary in the full matrix.
template <typename T>
void matmul_rows(const T* A, const T* B, T* C, std::size_t n, unsigned int block_dim,
                 std::size_t first_row, std::size_t row_count);

#endif
