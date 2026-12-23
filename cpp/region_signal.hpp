#pragma once

#include <pybind11/pybind11.h>

namespace dtp {
// Adds region_signal (deeptoolsr.region_signal's native core) to `module`.
void register_region_signal(pybind11::module_ &module);
}  // namespace dtp
