// Copyright 2026 Bytedance Ltd. and/or its affiliates
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <ATen/MapAllocator.h>
#include <torch/csrc/utils/pybind.h>

#include <memory>
#include <utility>

namespace py = pybind11;

namespace {

void release_mapping(void* context) {
    std::unique_ptr<c10::DataPtr> original(static_cast<c10::DataPtr*>(context));
    if (Py_IsInitialized() && PyGILState_Check()) {
        auto* mapping = at::MapAllocator::fromDataPtr(*original);
        py::gil_scoped_release release;
        mapping->close();
    }
    // The original deleter runs after GIL restoration. MapAllocator::close is idempotent.
}

bool arm(const at::Tensor& tensor) {
    if (!tensor.device().is_cpu() || !tensor.has_storage()) {
        return false;
    }
    const auto& storage = tensor.storage();
    auto* mapping = at::MapAllocator::fromDataPtr(storage.data_ptr());
    if (!mapping || !(mapping->flags() & at::ALLOCATOR_MAPPED_FROMFD)) {
        return false;
    }

    // Keep the original mapping alive until the last view releases its storage.
    // Subsequent aliases see our deleter and no longer match fromDataPtr.
    auto* original = new c10::DataPtr(std::move(storage.mutable_data_ptr()));
    storage.set_data_ptr_noswap(c10::DataPtr(
        original->get(), original, &release_mapping, original->device()));
    return true;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("arm", &arm);
}
