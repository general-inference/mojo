//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

// Checks the Metal plugin's buffer registry from inside the plugin. A kernel
// that touches a buffer missing from the residency set, or one already freed,
// can still run correctly, so residency and lifetime are checked against the
// plugin's own state.

#include "../lib/Metal/Context.h"
#include "../lib/Metal/Function.h"
#include "../lib/Metal/Memory.h"
#include "../lib/Metal/Queue.h"
#include "HAL/M_driver_context.h"
#include "HAL/M_driver_device.h"
#include "HAL/M_driver_driver.h"
#include "HAL/M_driver_event.h"
#include "HAL/M_driver_flag.h"
#include "HAL/M_driver_host_register.h"
#include "HAL/M_driver_memory.h"
#include "HAL/M_driver_queue.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <unistd.h>
#include <vector>

namespace {

class MetalRegistryTest : public ::testing::Test {
protected:
  void SetUp() override {
    M_driver_version version{M_DRIVER_INTERFACE_VERSION_MAJOR,
                             M_DRIVER_INTERFACE_VERSION_MINOR,
                             M_DRIVER_INTERFACE_VERSION_PATCH};
    ASSERT_EQ(M_driver_create(&version, &driver), M_DRIVER_STATUS_SUCCESS);
    M_driver_device_t device = nullptr;
    ASSERT_EQ(M_driver_device_get(driver, 0, &device), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_context_create(device, &context),
              M_DRIVER_STATUS_SUCCESS);
  }

  void TearDown() override {
    // A failed assertion can leave the queue blocked, and destroying the
    // context waits for its work.
    if (flag)
      M_driver_flag_signal(flag, 1);
    if (context)
      M_driver_context_destroy(context);
    if (driver)
      M_driver_destroy(driver);
  }

  // The GPU index holds exactly the host index's buffers, and the residency
  // set holds those plus the retired ones once its changes are committed.
  void expectIndexesAgree() {
    context->reapRetired();
    std::lock_guard<std::mutex> lock(context->mutex);
    ASSERT_EQ(context->gpuAllocations.size(), context->allocations.size());
    for (auto &[_, buffer] : context->allocations) {
      auto it = context->gpuAllocations.find(buffer->gpuAddress());
      ASSERT_NE(it, context->gpuAllocations.end());
      EXPECT_EQ(it->second, buffer.get());
    }
    EXPECT_EQ(context->residencySet->allocationCount(),
              context->allocations.size() + context->retired.size());
    for (auto &[_, buffer] : context->allocations)
      EXPECT_TRUE(context->residencySet->containsAllocation(buffer.get()));
    for (auto &entry : context->retired)
      EXPECT_TRUE(
          context->residencySet->containsAllocation(entry.buffer.get()));
  }

  // A retired buffer is untracked but still alive and resident. The caller
  // retains `buffer`, so it is safe to query after the plugin releases it.
  void expectRetired(MTL::Buffer *buffer, bool isRetired) {
    std::lock_guard<std::mutex> lock(context->mutex);
    for (auto &[_, tracked] : context->allocations)
      EXPECT_NE(tracked.get(), buffer);
    EXPECT_EQ(context->gpuAllocations.count(buffer->gpuAddress()), 0u);
    EXPECT_EQ(
        std::any_of(context->retired.begin(), context->retired.end(),
                    [&](auto &entry) { return entry.buffer.get() == buffer; }),
        isRetired);
    EXPECT_EQ(context->residencySet->containsAllocation(buffer), isRetired);
  }

  // Creates a queue whose command buffers wait on `flag` until it reaches 1,
  // with one fill committed behind the wait.
  void makeBlockedQueue() {
    ASSERT_EQ(M_driver_queue_create(context, &queue), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_flag_create(context, &flag), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(
        M_driver_queue_wait_flag(queue, flag, 1, M_DRIVER_FLAG_CONDITION_GEQ),
        M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &busy),
              M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(queue->fillMemory(busy, 0, 4096, 0, 1), M_DRIVER_STATUS_SUCCESS);
  }

  void unblockQueue() {
    ASSERT_EQ(M_driver_flag_signal(flag, 1), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_queue_synchronize(queue), M_DRIVER_STATUS_SUCCESS);
  }

  void destroyQueue() {
    EXPECT_EQ(M_driver_memory_free_sync(context, busy),
              M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(M_driver_queue_destroy(context, queue), M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(M_driver_flag_destroy(context, flag), M_DRIVER_STATUS_SUCCESS);
    queue = nullptr;
    flag = nullptr;
  }

  M_driver_queue_t queue = nullptr;
  M_driver_flag_t flag = nullptr;
  M_driver_memory_t busy = nullptr;
  M_driver_driver_t driver = nullptr;
  M_driver_context_t context = nullptr;
};

// Launches and synchronizes commit through `reapRetired`.
TEST_F(MetalRegistryTest, ResidencyChangesWaitForACommit) {
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_TRUE(context->residencyDirty);
  }
  context->reapRetired();
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_FALSE(context->residencyDirty);
  }
  EXPECT_EQ(M_driver_memory_free_sync(context, memory),
            M_DRIVER_STATUS_SUCCESS);
}

TEST_F(MetalRegistryTest, FreeSyncKeepsBufferUntilQueuedWorkCompletes) {
  ASSERT_NO_FATAL_FAILURE(makeBlockedQueue());
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(memory->mBuffer);

  ASSERT_EQ(M_driver_memory_free_sync(context, memory),
            M_DRIVER_STATUS_SUCCESS);
  expectRetired(buffer.get(), true);
  expectIndexesAgree();

  ASSERT_NO_FATAL_FAILURE(unblockQueue());
  expectRetired(buffer.get(), false);
  expectIndexesAgree();
  destroyQueue();
}

TEST_F(MetalRegistryTest, FreeAsyncKeepsBufferUntilQueuedWorkCompletes) {
  ASSERT_NO_FATAL_FAILURE(makeBlockedQueue());
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(memory->mBuffer);

  ASSERT_EQ(M_driver_memory_free_async(queue, memory), M_DRIVER_STATUS_SUCCESS);
  expectRetired(buffer.get(), true);
  expectIndexesAgree();

  ASSERT_NO_FATAL_FAILURE(unblockQueue());
  expectRetired(buffer.get(), false);
  expectIndexesAgree();
  destroyQueue();
}

// Destroying a queue does not wait for its work, so a later free must.
TEST_F(MetalRegistryTest, FreeSyncWaitsForADestroyedQueuesWork) {
  ASSERT_NO_FATAL_FAILURE(makeBlockedQueue());
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(memory->mBuffer);
  NS::SharedPtr<MTL::CommandBuffer> lastCommitted = queue->mLastCommitted;
  ASSERT_TRUE(lastCommitted);

  ASSERT_EQ(M_driver_queue_destroy(context, queue), M_DRIVER_STATUS_SUCCESS);
  queue = nullptr;
  ASSERT_EQ(M_driver_memory_free_sync(context, memory),
            M_DRIVER_STATUS_SUCCESS);
  expectRetired(buffer.get(), true);
  expectIndexesAgree();

  ASSERT_EQ(M_driver_flag_signal(flag, 1), M_DRIVER_STATUS_SUCCESS);
  lastCommitted->waitUntilCompleted();
  context->reapRetired();
  expectRetired(buffer.get(), false);
  expectIndexesAgree();
  EXPECT_EQ(M_driver_memory_free_sync(context, busy), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(M_driver_flag_destroy(context, flag), M_DRIVER_STATUS_SUCCESS);
  flag = nullptr;
}

// Retired entries wait on different queues, so one blocked queue must not
// hold back buffers whose own work has completed.
TEST_F(MetalRegistryTest, BlockedQueueDoesNotHoldBackOtherQueuesFrees) {
  ASSERT_NO_FATAL_FAILURE(makeBlockedQueue());
  M_driver_memory_t blocked = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &blocked),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> blockedBuffer = NS::RetainPtr(blocked->mBuffer);
  ASSERT_EQ(M_driver_memory_free_sync(context, blocked),
            M_DRIVER_STATUS_SUCCESS);

  M_driver_queue_t other = nullptr;
  ASSERT_EQ(M_driver_queue_create(context, &other), M_DRIVER_STATUS_SUCCESS);
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(memory->mBuffer);
  ASSERT_EQ(M_driver_memory_free_async(other, memory), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_synchronize(other), M_DRIVER_STATUS_SUCCESS);

  expectRetired(blockedBuffer.get(), true);
  expectRetired(buffer.get(), false);
  expectIndexesAgree();

  EXPECT_EQ(M_driver_queue_destroy(context, other), M_DRIVER_STATUS_SUCCESS);
  ASSERT_NO_FATAL_FAILURE(unblockQueue());
  expectRetired(blockedBuffer.get(), false);
  destroyQueue();
}

// A free removes the buffer from the set lazily, until the next commit or
// until the uncommitted removals reach the bound.
TEST_F(MetalRegistryTest, FreeDefersSmallRemovalsUntilACommit) {
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  uint64_t length = memory->mBuffer->length();
  context->reapRetired();

  ASSERT_EQ(M_driver_memory_free_sync(context, memory),
            M_DRIVER_STATUS_SUCCESS);
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_TRUE(context->residencyDirty);
    EXPECT_EQ(context->uncommittedRemovedBytes, length);
  }

  context->reapRetired();
  std::lock_guard<std::mutex> lock(context->mutex);
  EXPECT_FALSE(context->residencyDirty);
  EXPECT_EQ(context->uncommittedRemovedBytes, 0u);
}

TEST_F(MetalRegistryTest, FreeCommitsRemovalsAtTheBound) {
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(
      M_driver_memory_alloc_sync(
          context, M_driver_context::kMaxUncommittedRemovedBytes, &memory),
      M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(memory->mBuffer);
  context->reapRetired();

  ASSERT_EQ(M_driver_memory_free_sync(context, memory),
            M_DRIVER_STATUS_SUCCESS);
  std::lock_guard<std::mutex> lock(context->mutex);
  EXPECT_FALSE(context->residencyDirty);
  EXPECT_EQ(context->uncommittedRemovedBytes, 0u);
  EXPECT_FALSE(context->residencySet->containsAllocation(buffer.get()));
}

TEST_F(MetalRegistryTest, AllocAndFreeKeepIndexesInSync) {
  std::vector<M_driver_memory_t> memories;
  for (uint64_t size : {64u, 4096u, 65536u, 1u << 20}) {
    M_driver_memory_t memory = nullptr;
    ASSERT_EQ(M_driver_memory_alloc_sync(context, size, &memory),
              M_DRIVER_STATUS_SUCCESS);
    memories.push_back(memory);
    expectIndexesAgree();
  }
  for (M_driver_memory_t memory : memories) {
    MTL::Buffer *buffer = memory->mBuffer;
    ASSERT_EQ(M_driver_memory_free_sync(context, memory),
              M_DRIVER_STATUS_SUCCESS);
    expectIndexesAgree();
    std::lock_guard<std::mutex> lock(context->mutex);
    for (auto &[_, tracked] : context->allocations)
      EXPECT_NE(tracked.get(), buffer);
  }
}

TEST_F(MetalRegistryTest, RegisterAndUnregisterKeepIndexesInSync) {
  const size_t pageSize = static_cast<size_t>(getpagesize());
  const size_t size = 4 * pageSize;
  void *host = std::aligned_alloc(pageSize, size);
  ASSERT_NE(host, nullptr);

  M_driver_memory_t registered = nullptr;
  ASSERT_EQ(M_driver_memory_host_register(context, host, size, 0, &registered),
            M_DRIVER_STATUS_SUCCESS);
  expectIndexesAgree();
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_EQ(context->allocations.size(), 1u);
  }
  // Scoped so the no-copy buffer never outlives its pages.
  {
    NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(registered->mBuffer);
    const NS::UInteger tracked = buffer->retainCount();

    // The caller owns the range again on return, so the removal is committed
    // before `expectIndexesAgree` commits anything.
    ASSERT_EQ(M_driver_memory_host_unregister(context, registered),
              M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(buffer->retainCount(), tracked - 2);
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_FALSE(context->residencyDirty);
  }
  expectIndexesAgree();
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_TRUE(context->allocations.empty());
  }
  std::free(host);
}

// The plugin drops its reference at a free with no pending work, so only the
// residency set keeps the buffer alive until the removal is committed. The
// test holds its own reference, so counting never touches a freed object.
TEST_F(MetalRegistryTest, SetKeepsAFreedBufferUntilTheRemovalCommits) {
  M_driver_memory_t memory = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &memory),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> buffer = NS::RetainPtr(memory->mBuffer);
  context->reapRetired();
  const NS::UInteger tracked = buffer->retainCount();

  ASSERT_EQ(M_driver_memory_free_sync(context, memory),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(buffer->retainCount(), tracked - 1);

  context->reapRetired();
  EXPECT_EQ(buffer->retainCount(), tracked - 2);
  EXPECT_FALSE(context->residencySet->containsAllocation(buffer.get()));
}

// An alloc releases what earlier frees no longer need before it allocates,
// and `memory_info` also commits their removals.
TEST_F(MetalRegistryTest, AllocReturnsFreedMemoryFirst) {
  ASSERT_NO_FATAL_FAILURE(makeBlockedQueue());
  M_driver_memory_t used = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &used),
            M_DRIVER_STATUS_SUCCESS);
  NS::SharedPtr<MTL::Buffer> usedBuffer = NS::RetainPtr(used->mBuffer);
  NS::SharedPtr<MTL::CommandBuffer> lastCommitted = queue->mLastCommitted;
  ASSERT_EQ(M_driver_memory_free_sync(context, used), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_flag_signal(flag, 1), M_DRIVER_STATUS_SUCCESS);
  lastCommitted->waitUntilCompleted();
  expectRetired(usedBuffer.get(), true);

  // The retired buffer's work has completed.
  M_driver_memory_t idle = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &idle),
            M_DRIVER_STATUS_SUCCESS);
  expectRetired(usedBuffer.get(), false);
  NS::SharedPtr<MTL::Buffer> idleBuffer = NS::RetainPtr(idle->mBuffer);
  // As a launch would. Removing an uncommitted addition drops it at once.
  context->reapRetired();

  // Nothing is in flight, so this removal is only left uncommitted, and the
  // set still holds the buffer. An alloc does not commit it; `memory_info`
  // does, so the allocated size it reads is current.
  ASSERT_EQ(M_driver_memory_free_sync(context, idle), M_DRIVER_STATUS_SUCCESS);
  const NS::UInteger heldBySet = idleBuffer->retainCount();
  M_driver_memory_t next = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &next),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(idleBuffer->retainCount(), heldBySet);
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_EQ(context->uncommittedRemovedBytes, idleBuffer->length());
  }
  uint64_t freeBytes = 0;
  uint64_t totalBytes = 0;
  ASSERT_EQ(M_driver_context_memory_info(context, &freeBytes, &totalBytes),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(idleBuffer->retainCount(), heldBySet - 1);
  {
    std::lock_guard<std::mutex> lock(context->mutex);
    EXPECT_EQ(context->uncommittedRemovedBytes, 0u);
  }
  EXPECT_EQ(M_driver_memory_free_sync(context, next), M_DRIVER_STATUS_SUCCESS);
  destroyQueue();
}

class MetalBatchTest : public MetalRegistryTest {
protected:
  void SetUp() override {
    MetalRegistryTest::SetUp();
    auto pool = NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
    ASSERT_EQ(M_driver_queue_create(context, &queue), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &busy),
              M_DRIVER_STATUS_SUCCESS);
    *counter() = 0;
    auto *device = context->device->mDevice;
    NS::Error *error = nullptr;
    auto library = NS::TransferPtr(
        device->newLibrary(NS::String::string(R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Args { device uint *value; };
kernel void increment(device Args &args [[buffer(0)]]) { ++*args.value; }
)MSL",
                                              NS::UTF8StringEncoding),
                           nullptr, &error));
    ASSERT_NE(library.get(), nullptr);
    auto kernel = NS::TransferPtr(library->newFunction(
        NS::String::string("increment", NS::UTF8StringEncoding)));
    ASSERT_NE(kernel.get(), nullptr);
    function.pipelineState =
        NS::TransferPtr(device->newComputePipelineState(kernel.get(), &error));
    ASSERT_NE(function.pipelineState.get(), nullptr);
    function.context = context;
    function.name = "increment";
    function.argumentCount = 1;
    function.mayPrint = false;
    ASSERT_EQ(M_driver_queue_set_batch_limit_v1(queue, 8),
              M_DRIVER_STATUS_SUCCESS);
  }

  void TearDown() override {
    if (flag)
      M_driver_flag_signal(flag, 1);
    if (queue)
      EXPECT_EQ(M_driver_queue_destroy(context, queue),
                M_DRIVER_STATUS_SUCCESS);
    if (busy)
      EXPECT_EQ(M_driver_memory_free_sync(context, busy),
                M_DRIVER_STATUS_SUCCESS);
    MetalRegistryTest::TearDown();
  }

  uint32_t *counter() {
    return reinterpret_cast<uint32_t *>(busy->hostAddress());
  }
  M_driver_function function{};
  M_driver_status_t dispatch(M_driver_queue_t q, uint32_t attributes = 0,
                             uint64_t offset = 0) {
    M_driver_queue_execute_config_t config{};
    config.mode = M_DRIVER_QUEUE_EXECUTE_MODE_GPU;
    config.config.gpu.grid = {1, 1, 1};
    config.config.gpu.block = {1, 1, 1};
    config.config.gpu.num_attributes = attributes;
    uint64_t ptr = busy->mBuffer->gpuAddress() + offset;
    uint64_t size = sizeof(ptr);
    void *arg = &ptr;
    return M_driver_queue_execute(q, &function, &config, &arg, &size, 1);
  }

  void handoff(bool secondContext) {
    M_driver_context_t peer = context;
    if (secondContext)
      ASSERT_EQ(M_driver_context_create(context->device, &peer),
                M_DRIVER_STATUS_SUCCESS);
    M_driver_queue_t consumer = nullptr;
    ASSERT_EQ(M_driver_queue_create(peer, &consumer), M_DRIVER_STATUS_SUCCESS);
    M_driver_event_t ready = nullptr, done = nullptr;
    ASSERT_EQ(M_driver_event_create(context, M_DRIVER_EVENT_FLAG_NONE, &ready),
              M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(
        M_driver_event_create(peer, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &done),
        M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_queue_record_event(queue, ready),
              M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_queue_wait_for_events(consumer, &ready, 1),
              M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_queue_record_event(consumer, done),
              M_DRIVER_STATUS_SUCCESS);
    // Nothing touches the producer again until the deadline. A rescue drain
    // after failure lets Metal finish outstanding waits before destruction.
    bool completed = false;
    auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    do {
      ASSERT_EQ(M_driver_is_event_ready(peer, done, &completed),
                M_DRIVER_STATUS_SUCCESS);
      if (completed)
        break;
      usleep(1000);
    } while (std::chrono::steady_clock::now() < until);
    EXPECT_TRUE(completed) << "producer submissions: " << queue->mTimelineSeq;
    EXPECT_EQ(M_driver_queue_synchronize(queue), M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(M_driver_queue_synchronize(consumer), M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(*counter(), 1u);
    EXPECT_EQ(M_driver_event_destroy(context, ready), M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(M_driver_event_destroy(peer, done), M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(M_driver_queue_destroy(peer, consumer), M_DRIVER_STATUS_SUCCESS);
    if (secondContext)
      EXPECT_EQ(M_driver_context_destroy(peer), M_DRIVER_STATUS_SUCCESS);
  }
};

TEST_F(MetalBatchTest, IdleProducerAcrossContexts) { handoff(true); }
TEST_F(MetalBatchTest, IdleProducerAcrossQueues) { handoff(false); }

TEST_F(MetalBatchTest, SerialDispatchAndPartialFlush) {
  bool ordered = false;
  ASSERT_EQ(M_driver_queue_is_stream(queue, &ordered), M_DRIVER_STATUS_SUCCESS);
  ASSERT_TRUE(ordered);
  for (int i = 0; i < 8; i++)
    ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 1u);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 1u);
  ASSERT_EQ(M_driver_queue_flush_v1(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_flush_v1(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 2u);
  ASSERT_EQ(M_driver_queue_synchronize(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(*counter(), 9u);
}

TEST_F(MetalBatchTest, SameQueueAndRerecord) {
  M_driver_event_t event = nullptr;
  ASSERT_EQ(M_driver_event_create(context, M_DRIVER_EVENT_FLAG_NONE, &event),
            M_DRIVER_STATUS_SUCCESS);
  M_driver_queue_t other = nullptr;
  ASSERT_EQ(M_driver_queue_create(context, &other), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_set_batch_limit_v1(other, 8),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 0u);
  ASSERT_EQ(M_driver_queue_record_event(queue, event), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_wait_for_events(queue, &event, 1),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_record_event(queue, event), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_wait_for_events(other, &event, 1),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(other), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(other->mTimelineSeq, 0u);
  ASSERT_EQ(M_driver_queue_record_event(other, event), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_wait_for_events(queue, &event, 1),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_event_destroy(context, event), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_destroy(context, other), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_synchronize(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(*counter(), 4u);
}

TEST_F(MetalBatchTest, HostEventAndCopies) {
  M_driver_event_t event = nullptr;
  ASSERT_EQ(
      M_driver_event_create(context, M_DRIVER_EVENT_FLAG_CPU_VISIBLE, &event),
      M_DRIVER_STATUS_SUCCESS);
  for (unsigned i = 1; i <= 2; ++i) {
    ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_queue_record_event(queue, event),
              M_DRIVER_STATUS_SUCCESS);
    ASSERT_EQ(M_driver_event_synchronize(context, event),
              M_DRIVER_STATUS_SUCCESS);
    EXPECT_EQ(*counter(), i);
  }
  ASSERT_EQ(M_driver_event_destroy(context, event), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  uint32_t value = 0;
  ASSERT_EQ(queue->copyFromDevice(&value, busy, 0, 4), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(value, 3u);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  value = 41;
  ASSERT_EQ(queue->copyToDevice(busy, 0, &value, 4), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  M_driver_memory_t dst = nullptr;
  ASSERT_EQ(M_driver_memory_alloc_sync(context, 4096, &dst),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(queue->copyIntraDevice(dst, 0, busy, 0, 4),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(queue->fillMemory(busy, 0, 4, 7, 4), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_synchronize(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(*counter(), 8u);
  EXPECT_EQ(*reinterpret_cast<uint32_t *>(dst->hostAddress()), 42u);
  EXPECT_EQ(M_driver_memory_free_sync(context, dst), M_DRIVER_STATUS_SUCCESS);
}

TEST_F(MetalBatchTest, ExportAndErrors) {
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(dispatch(queue, 1), M_DRIVER_STATUS_UNSUPPORTED);
  EXPECT_EQ(M_driver_queue_set_batch_limit_v1(queue, 2049),
            M_DRIVER_STATUS_INVALID_ARG);
  M_driver_event_t missing = nullptr;
  EXPECT_EQ(M_driver_queue_wait_for_events(queue, &missing, 1),
            M_DRIVER_STATUS_BAD_EVENT);
  EXPECT_EQ(queue->mTimelineSeq, 0u);
  uint64_t native = 0;
  ASSERT_EQ(M_driver_queue_property(
                queue, M_DRIVER_QUEUE_PROPERTY_NATIVE_HANDLE, &native),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_NE(native, 0u);
  EXPECT_EQ(queue->mTimelineSeq, 1u);
  EXPECT_EQ(M_driver_queue_set_batch_limit_v1(queue, 8),
            M_DRIVER_STATUS_UNSUPPORTED);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 2u);
  ASSERT_EQ(M_driver_queue_synchronize(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(*counter(), 2u);
}

TEST_F(MetalBatchTest, AsyncFreeRetainsPendingWrite) {
  ASSERT_EQ(M_driver_flag_create(context, &flag), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(
      M_driver_queue_wait_flag(queue, flag, 1, M_DRIVER_FLAG_CONDITION_GEQ),
      M_DRIVER_STATUS_SUCCESS);
  auto buffer = NS::RetainPtr(busy->mBuffer);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_memory_free_async(queue, busy), M_DRIVER_STATUS_SUCCESS);
  busy = nullptr;
  expectRetired(buffer.get(), true);
  unblockQueue();
  expectRetired(buffer.get(), false);
  EXPECT_EQ(*static_cast<uint32_t *>(buffer->contents()), 1u);
  EXPECT_EQ(M_driver_flag_destroy(context, flag), M_DRIVER_STATUS_SUCCESS);
  flag = nullptr;
}

TEST_F(MetalBatchTest, DestroyQueueThenContextDrainsRetiredWork) {
  auto buffer = NS::RetainPtr(busy->mBuffer);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_destroy(context, queue), M_DRIVER_STATUS_SUCCESS);
  queue = nullptr;
  ASSERT_EQ(M_driver_memory_free_sync(context, busy), M_DRIVER_STATUS_SUCCESS);
  busy = nullptr;
  ASSERT_EQ(M_driver_context_destroy(context), M_DRIVER_STATUS_SUCCESS);
  context = nullptr;
  EXPECT_EQ(*static_cast<uint32_t *>(buffer->contents()), 1u);
}

TEST_F(MetalBatchTest, SyncFreeFlushesBothQueues) {
  M_driver_queue_t other = nullptr;
  ASSERT_EQ(M_driver_queue_create(context, &other), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_set_batch_limit_v1(other, 8),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_flag_create(context, &flag), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(
      M_driver_queue_wait_flag(queue, flag, 1, M_DRIVER_FLAG_CONDITION_GEQ),
      M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  // A second queue must retain its own pending work even while the first
  // queue is blocked. Use a disjoint word to avoid racing the increments.
  auto buffer = NS::RetainPtr(busy->mBuffer);
  auto *words = static_cast<uint32_t *>(buffer->contents());
  words[1] = 0;
  ASSERT_EQ(dispatch(other, 0, 4), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(queue->mTimelineSeq, 0u);
  ASSERT_EQ(other->mTimelineSeq, 0u);
  ASSERT_EQ(M_driver_memory_free_sync(context, busy), M_DRIVER_STATUS_SUCCESS);
  busy = nullptr;
  EXPECT_EQ(queue->mTimelineSeq, 1u);
  EXPECT_EQ(other->mTimelineSeq, 1u);
  expectRetired(buffer.get(), true);
  ASSERT_EQ(M_driver_queue_synchronize(other), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(words[1], 1u);
  expectRetired(buffer.get(), true);
  unblockQueue();
  EXPECT_EQ(words[0], 1u);
  expectRetired(buffer.get(), false);
  EXPECT_EQ(M_driver_queue_destroy(context, other), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(M_driver_flag_destroy(context, flag), M_DRIVER_STATUS_SUCCESS);
  flag = nullptr;
}

TEST_F(MetalBatchTest, FlagPublishesPartialBatch) {
  ASSERT_EQ(M_driver_flag_create(context, &flag), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_queue_signal_flag(queue, flag, 1),
            M_DRIVER_STATUS_SUCCESS);
  uint64_t value = 0;
  auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!value && std::chrono::steady_clock::now() < until) {
    ASSERT_EQ(M_driver_flag_load(flag, &value), M_DRIVER_STATUS_SUCCESS);
    if (!value)
      usleep(1000);
  }
  EXPECT_EQ(value, 1u);
  if (value)
    EXPECT_EQ(*counter(), 1u);
  EXPECT_EQ(M_driver_flag_destroy(context, flag), M_DRIVER_STATUS_SUCCESS);
  flag = nullptr;
}

TEST_F(MetalBatchTest, AdaptiveStartsSmallAndHonorsFixedOverride) {
  ASSERT_EQ(M_driver_queue_set_batch_limit_v1(queue, 0),
            M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(M_driver_flag_create(context, &flag), M_DRIVER_STATUS_SUCCESS);
  ASSERT_EQ(
      M_driver_queue_wait_flag(queue, flag, 1, M_DRIVER_FLAG_CONDITION_GEQ),
      M_DRIVER_STATUS_SUCCESS);
  for (int i = 0; i < 4; i++)
    ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 1u);
  // The first batch cannot finish until the host signals the flag.
  for (int i = 0; i < 7; i++)
    ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 1u);
  ASSERT_EQ(M_driver_queue_set_batch_limit_v1(queue, 1),
            M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 2u);
  ASSERT_EQ(dispatch(queue), M_DRIVER_STATUS_SUCCESS);
  EXPECT_EQ(queue->mTimelineSeq, 3u);
  unblockQueue();
  EXPECT_EQ(*counter(), 12u);
  EXPECT_EQ(M_driver_flag_destroy(context, flag), M_DRIVER_STATUS_SUCCESS);
  flag = nullptr;
}

} // namespace
