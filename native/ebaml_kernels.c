/* The C shim between cffi and the Lean kernels. Each function copies the buffers of the caller into Lean objects,
   calls one export of EBaMlKernels, copies the result into a buffer of the caller and releases every Lean object.
   Python never holds a Lean object. */
#include <lean/lean.h>
#include <stdint.h>
#include <string.h>

#include "ebaml_kernels.h"

/* The runtime exports these two functions, but lean.h does not declare them. */
void lean_initialize_runtime_module(void);
void lean_initialize_thread(void);
lean_object *initialize_ebaml__kernels_EBaMlKernels(uint8_t builtin);
lean_object *ebaml_group_starts(lean_object *flat, size_t bin_count, size_t width, double threshold);

/* The runtime keeps a heap for each thread. A thread that the runtime did not start must register itself before it
   touches a Lean object. */
static _Thread_local int thread_is_registered = 0;

int ebaml_kernels_start(void) {
    lean_initialize_runtime_module();
    lean_object *result = initialize_ebaml__kernels_EBaMlKernels(1);
    int failed = !lean_io_result_is_ok(result);
    lean_dec_ref(result);
    if (failed) {
        return 1;
    }
    lean_io_mark_end_initialization();
    thread_is_registered = 1;
    return 0;
}

static void register_thread(void) {
    if (!thread_is_registered) {
        lean_initialize_thread();
        thread_is_registered = 1;
    }
}

static lean_object *float_array_of(const double *values, size_t count) {
    lean_object *array = lean_alloc_sarray(sizeof(double), count, count);
    if (count > 0) {
        memcpy(lean_float_array_cptr(array), values, count * sizeof(double));
    }
    return array;
}

int64_t ebaml_kernel_group_starts(const double *scores, size_t bin_count, size_t width, double threshold,
                                  size_t *starts, size_t capacity) {
    if (capacity < bin_count) {
        return -1;
    }
    register_thread();
    lean_object *result = ebaml_group_starts(float_array_of(scores, bin_count * width), bin_count, width, threshold);
    size_t group_count = lean_array_size(result);
    for (size_t group = 0; group < group_count; group++) {
        starts[group] = lean_unbox_usize(lean_array_get_core(result, group));
    }
    lean_dec(result);
    return (int64_t)group_count;
}
