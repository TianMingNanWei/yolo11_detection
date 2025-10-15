/***********************************************************************************************************************
 * File Name    : performance_monitor.h
 * Description  : Performance monitoring class for tracking FPS, latency, and frame statistics
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#ifndef PERFORMANCE_MONITOR_H
#define PERFORMANCE_MONITOR_H

#include "../common.h"
#include "../config.h"
#include <mutex>
#include <deque>
#include <atomic>

class PerformanceMonitor {
public:
    PerformanceMonitor();
    ~PerformanceMonitor();

    // Update performance metrics with frame data
    void UpdateMetrics(const FrameData& frame_data);

    // Record frame drop
    void RecordFrameDrop();

    // Get current performance statistics
    PerformanceStats GetStats();

    // Reset all statistics
    void Reset();

    // Start/stop monitoring
    void Start();
    void Stop();

    // Check if monitoring is active
    bool IsActive() const { return is_active_.load(); }

private:
    // Calculate moving average FPS
    float CalculateFPS();

    // Calculate average latency
    float CalculateAverageLatency();

    // Update history buffers
    void UpdateHistory(float fps, float latency_ms, float inference_ms);

    // Thread safety
    mutable std::mutex mutex_;

    // Statistics
    std::atomic<uint64_t> frames_processed_{0};
    std::atomic<uint64_t> frames_dropped_{0};
    std::atomic<bool> is_active_{false};

    // Timing
    uint64_t start_time_us_;
    uint64_t last_update_time_us_;

    // History for moving averages
    std::deque<float> fps_history_;
    std::deque<float> latency_history_;
    std::deque<float> inference_time_history_;

    // Current frame statistics
    float current_fps_;
    float current_latency_ms_;
    float current_inference_ms_;
    uint32_t current_detection_count_;

    // Frame timing for FPS calculation
    std::deque<uint64_t> frame_timestamps_;
    static constexpr size_t FPS_WINDOW_SIZE = 30;
};

#endif // PERFORMANCE_MONITOR_H
