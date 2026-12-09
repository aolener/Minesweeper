#pragma once
#include <queue>
#include <vector>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace minesweeper {

class ActiveChunkQueue {
private:
    std::queue<int> queue_;
    std::vector<uint8_t> in_queue_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<bool> stopped_{false};
    std::atomic<int> active_workers_{0};

public:
    ActiveChunkQueue() = default;

    void init(size_t num_chunks) {
        std::lock_guard<std::mutex> lock(mtx_);
        std::queue<int> empty;
        queue_.swap(empty);
        in_queue_.assign(num_chunks, 0);
        stopped_ = false;
        active_workers_ = 0;
    }

    // Push a chunk ID onto the active queue (deduplicated when initialized)
    void push(int chunk_id) {
        bool pushed = false;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            if (in_queue_.empty()) {
                queue_.push(chunk_id);
                pushed = true;
            } else if (chunk_id >= 0 && static_cast<size_t>(chunk_id) < in_queue_.size() && !in_queue_[chunk_id]) {
                in_queue_[chunk_id] = 1;
                queue_.push(chunk_id);
                pushed = true;
            }
        }
        if (pushed) cv_.notify_one();
    }

    // Push a batch of chunk IDs under a single lock acquisition
    void push_batch(const std::vector<int>& chunk_ids) {
        int pushed = 0;
        {
            std::lock_guard<std::mutex> lock(mtx_);
            for (int chunk_id : chunk_ids) {
                if (in_queue_.empty()) {
                    queue_.push(chunk_id);
                    pushed++;
                } else if (chunk_id >= 0 && static_cast<size_t>(chunk_id) < in_queue_.size() && !in_queue_[chunk_id]) {
                    in_queue_[chunk_id] = 1;
                    queue_.push(chunk_id);
                    pushed++;
                }
            }
        }
        if (pushed == 1) cv_.notify_one();
        else if (pushed > 1) cv_.notify_all();
    }

    // Pop an active chunk ID. Returns true if an item was acquired, false if stopped/finished.
    bool pop(int& chunk_id) {
        std::unique_lock<std::mutex> lock(mtx_);
        active_workers_++;

        while (queue_.empty() && !stopped_) {
            active_workers_--;
            // If all workers are idle and the queue is empty, work is finished
            if (active_workers_ == 0 && queue_.empty()) {
                stopped_ = true;
                cv_.notify_all();
                return false;
            }
            cv_.wait(lock);
            active_workers_++;
        }

        if (stopped_ && queue_.empty()) {
            active_workers_--;
            return false;
        }

        chunk_id = queue_.front();
        queue_.pop();
        if (chunk_id >= 0 && static_cast<size_t>(chunk_id) < in_queue_.size()) {
            in_queue_[chunk_id] = 0;
        }
        active_workers_--;
        return true;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stopped_ = true;
        }
        cv_.notify_all();
    }

    bool is_stopped() const {
        return stopped_;
    }

    size_t size() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return queue_.size();
    }

    bool empty() const {
        std::lock_guard<std::mutex> lock(mtx_);
        return queue_.empty();
    }
};

} // namespace minesweeper
