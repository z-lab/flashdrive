#include <torch/extension.h>

// The only op this extension provides is `rotation::rotate`, registered via
// TORCH_LIBRARY in src/rotation.cu. This module exists so that
// `import paroquant_kernels._C` loads the extension and triggers that static
// registration; it exports no pybind functions of its own.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}
