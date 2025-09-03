/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_PJRT_EXTENSIONS_TPU_CALLBACKS_TPU_CALLBACKS_EXTENSION_H_
#define XLA_PJRT_EXTENSIONS_TPU_CALLBACKS_TPU_CALLBACKS_EXTENSION_H_

#include <stddef.h>
#include <stdint.h>

#include "xla/pjrt/c/pjrt_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

// This extension provides functionality for registering TPU callbacks.

#define PJRT_API_TPU_TOPOLOGY_EXTENSION_VERSION 1

// ---------------------------------- Methods ----------------------------------

// A TPU ICI Slice's failure as captured by SliceBuilder. The failure detected
// could be because of software, hardware, or firmware issues. It surfaces to
// SliceBuilder via software polling APIs.
enum class SliceFailureType : int32_t {
  // An undefined slice failure.
  SLICE_FAILURE_UNKNOWN = 0,

  // Slice failure during slice initialization (ICI network config) phase.
  SLICE_FAILURE_INIT_ERROR = 1,

  // Slice failure when a worker is disconnected from the rest of the job after
  // the heartbeat check threshold is reached.
  SLICE_FAILURE_WORKER_UNAVAILABLE = 2,

  // Slice failure due to a flapping task, potentially caused by fast task
  // restart, which leads to mis-configuring a previous built slice in a job.
  // This failure scenario is amenable to job quick_exit.
  SLICE_FAILURE_FLAPPING_TASK_ERROR = 3,

  // Slice failure injected by software, e.g., from the TPU runtime to mimic
  // slice hardware error for various control actions, or for testing purpose.
  SLICE_FAILURE_SW_INJECT_ERROR = 4,

  // Slice failure due to a chip driver reporting some error (could correspond
  // to bad TPU or ICI link going down) as perceived from SliceBuilder
  // software polling after the slice has been successfully built.
  SLICE_FAILURE_CHIP_DRIVER_ERROR = 5
};

struct PJRT_Tpu_Callbacks_AddSliceBuilderCallback_Args {
  size_t struct_size;
  PJRT_Extension_Base* extension_start;
  PJRT_Client* client;

  // A callback to be registered.
  PJRT_Error* (*on_failure_callback)(SliceFailureType slice_failure_type,
                                     void* user_arg);
  // `on_failure_callback_arg` will be passed to `on_failure_callback` as
  // `user_arg` argument.
  void* on_failure_callback_arg;
};
PJRT_DEFINE_STRUCT_TRAITS(PJRT_Tpu_Callbacks_AddSliceBuilderCallback_Args,
                          on_failure_callback_arg);

// Registers a callback to be called when a slice failure occurs.
typedef PJRT_Error* PJRT_Tpu_Callbacks_AddSliceBuilderCallback(
    PJRT_Tpu_Callbacks_AddSliceBuilderCallback_Args* args);

// --------------------------- Extension entrypoint ----------------------------

typedef struct PJRT_Tpu_Callbacks_Extension {
  PJRT_Extension_Base base;
  PJRT_Tpu_Callbacks_AddSliceBuilderCallback* add_slice_builder_callback;
} PJRT_Tpu_Callbacks_Extension;
PJRT_DEFINE_STRUCT_TRAITS(PJRT_Tpu_Callbacks_Extension,
                          add_slice_builder_callback);

#ifdef __cplusplus
}
#endif

#endif  // XLA_PJRT_EXTENSIONS_TPU_CALLBACKS_TPU_CALLBACKS_EXTENSION_H_
