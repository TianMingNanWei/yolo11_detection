/***********************************************************************************************************************
 * File Name    : frame_queue.h
 * Description  : Thread-safe frame queue for inter-thread communication
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#ifndef FRAME_QUEUE_H
#define FRAME_QUEUE_H

#include "../common.h"
#include "../config.h"
#include <queue>
#include <mutex>
#include <condition_variable>
#include <memory>

template<typename T>
class ThreadSafeQueue {
public:
    ThreadSafeQueue(size_t max_size = FRAME_QUEUE_SIZE)
        : max_size_(max_size), is_closed_(false) {}

    ~ThreadSafeQueue() {
        Close();
    }

    // Push item to queue (blocks if queue is full)
    bool Push(const T& item, uint32_t timeout_ms = 100) {
        std::unique_lock<std::mutex> lock(mutex_);

        // Wait for space or timeout
        if (!cv_not_full_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                    [this] { return queue_.size() < max_size_ || is_closed_; })) {
            return false; // Timeout
        }

        if (is_closed_) {
            return false;
        }

        queue_.push(item);
        cv_not_empty_.notify_one();
        return true;
    }

    // Try to push item (non-blocking)
    bool TryPush(const T& item) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (is_closed_ || queue_.size() >= max_size_) {
            return false;
        }

        queue_.push(item);
        cv_not_empty_.notify_one();
        return true;
    }

    // Pop item from queue (blocks if queue is empty)
    bool Pop(T& item, uint32_t timeout_ms = 1000) {
        std::unique_lock<std::mutex> lock(mutex_);

        // Wait for data or timeout
        if (!cv_not_empty_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                                     [this] { return !queue_.empty() || is_closed_; })) {
            return false; // Timeout
        }

        if (is_closed_ && queue_.empty()) {
            return false;
        }

        item = queue_.front();
        queue_.pop();
        cv_not_full_.notify_one();
        return true;
    }

    // Try to pop item (non-blocking)
    bool TryPop(T& item) {
        std::lock_guard<std::mutex> lock(mutex_);

        if (queue_.empty()) {
            return false;
        }

        item = queue_.front();
        queue_.pop();
        cv_not_full_.notify_one();
        return true;
    }

    // Get current queue size
    size_t Size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size();
    }

    // Check if queue is empty
    bool IsEmpty() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.empty();
    }

    // Check if queue is full
    bool IsFull() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return queue_.size() >= max_size_;
    }

    // Clear all items
    void Clear() {
        std::lock_guard<std::mutex> lock(mutex_);
        while (!queue_.empty()) {
            queue_.pop();
        }
        cv_not_full_.notify_all();
    }

    // Close queue (unblocks all waiting threads)
    void Close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            is_closed_ = true;
        }
        cv_not_empty_.notify_all();
        cv_not_full_.notify_all();
    }

    // Reopen closed queue
    void Reopen() {
        std::lock_guard<std::mutex> lock(mutex_);
        is_closed_ = false;
    }

    // Check if queue is closed
    bool IsClosed() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return is_closed_;
    }

private:
    std::queue<T> queue_;
    mutable std::mutex mutex_;
    std::condition_variable cv_not_empty_;
    std::condition_variable cv_not_full_;
    size_t max_size_;
    bool is_closed_;
};

// Specialized frame queue
using FrameQueue = ThreadSafeQueue<std::shared_ptr<FrameData>>;

#endif // FRAME_QUEUE_H
