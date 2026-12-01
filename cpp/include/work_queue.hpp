#pragma once
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>

namespace minesweeper {

class ActiveChunkQueue {
private:
    std::queue<int> queue_;
    mutable std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<bool> stopped_{false};
    std::atomic<int> active_workers_{0};

public:
    ActiveChunkQueue() = default;

    // Push a chunk ID onto the active queue
    void push(int chunk_id) {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            queue_.push(chunk_id);
        }
        cv_.notify_one();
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
