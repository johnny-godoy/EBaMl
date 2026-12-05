/* The C interface of the Lean kernels. cffi reads this file as its cdef, so it holds plain declarations only. */

/* Start the Lean runtime and the kernel library. Call it once, before any other function, from one thread.
   Returns 0 on success and 1 if the initializer of the library failed. */
int ebaml_kernels_start(void);

/* Kernel K1. Write the first bin of each group of `bin_count` bins with `width` scores each into `starts`.
   `scores` holds the scores row by row. Returns the number of groups, or -1 if `capacity` is smaller than
   `bin_count`. */
int64_t ebaml_kernel_group_starts(const double *scores, size_t bin_count, size_t width, double threshold,
                                  size_t *starts, size_t capacity);
