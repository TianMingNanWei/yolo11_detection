/***********************************************************************************************************************
 * File Name    : performance_monitor.cpp
 * Description  : Performance monitoring implementation
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#include "../../include/performance/performance_monitor.h"
#include <algorithm>
#include <numeric>

PerformanceMonitor::PerformanceMonitor()
    : start_time_us_(0),
      last_update_time_us_(0),
      current_fps_(0.0f),
      current_latency_ms_(0.0f),
      current_inference_ms_(0.0f),
      current_detection_count_(0) {
}

PerformanceMonitor::~PerformanceMonitor() {
    Stop();
}

void PerformanceMonitor::Start() {
    std::lock_guard<std::mutex> lock(mutex_);
    start_time_us_ = GetCurrentTimeMicroseconds();
    last_update_time_us_ = start_time_us_;
    is_active_.store(true);
    LOG_INFO("Performance monitoring started");
}

void PerformanceMonitor::Stop() {
    is_active_.store(false);
    LOG_INFO("Performance monitoring stopped");
}

void PerformanceMonitor::Reset() {
    std::lock_guard<std::mutex> lock(mutex_);

    frames_processed_.store(0);
    frames_dropped_.store(0);

    fps_history_.clear();
    latency_history_.clear();
    inference_time_history_.clear();
    frame_timestamps_.clear();

    current_fps_ = 0.0f;
    current_latency_ms_ = 0.0f;
    current_inference_ms_ = 0.0f;
    current_detection_count_ = 0;

    start_time_us_ = GetCurrentTimeMicroseconds();
    last_update_time_us_ = start_time_us_;

    LOG_INFO("Performance statistics reset");
}

void PerformanceMonitor::UpdateMetrics(const FrameData& frame_data) {
    if (!is_active_.load()) return;

    std::lock_guard<std::mutex> lock(mutex_);

    // Increment processed frame count
    frames_processed_.fetch_add(1);

    // Calculate latency (capture to display)
    float latency_ms = GetTimeDiffMs(frame_data.timestamp_capture, frame_data.timestamp_display);

    // Calculate inference time
    float inference_ms = GetTimeDiffMs(frame_data.timestamp_inference_start,
                                       frame_data.timestamp_inference_end);

    // Update current statistics
    current_latency_ms_ = latency_ms;
    current_inference_ms_ = inference_ms;
    current_detection_count_ = static_cast<uint32_t>(frame_data.detections.size());

    // Add frame timestamp for FPS calculation
    frame_timestamps_.push_back(frame_data.timestamp_capture);
    if (frame_timestamps_.size() > FPS_WINDOW_SIZE) {
        frame_timestamps_.pop_front();
    }

    // Calculate FPS
    current_fps_ = CalculateFPS();

    // Update history buffers
    UpdateHistory(current_fps_, latency_ms, inference_ms);

    last_update_time_us_ = GetCurrentTimeMicroseconds();
}

void PerformanceMonitor::RecordFrameDrop() {
    frames_dropped_.fetch_add(1);
}

PerformanceStats PerformanceMonitor::GetStats() {
    std::lock_guard<std::mutex> lock(mutex_);

    PerformanceStats stats;
    stats.fps = current_fps_;
    stats.latency_ms = CalculateAverageLatency();
    stats.inference_time_ms = current_inference_ms_;
    stats.frames_processed = frames_processed_.load();
    stats.frames_dropped = frames_dropped_.load();
    stats.detection_count = current_detection_count_;

    // Calculate average times from history
    if (!latency_history_.empty()) {
        stats.latency_ms = std::accumulate(latency_history_.begin(),
                                           latency_history_.end(), 0.0f) / latency_history_.size();
    }

    if (!inference_time_history_.empty()) {
        stats.inference_time_ms = std::accumulate(inference_time_history_.begin(),
                                                  inference_time_history_.end(), 0.0f) /
                                 inference_time_history_.size();
    }

    return stats;
}

float PerformanceMonitor::CalculateFPS() {
    if (frame_timestamps_.size() < 2) {
        return 0.0f;
    }

    // Calculate FPS based on time difference between first and last frame in window
    uint64_t time_span_us = frame_timestamps_.back() - frame_timestamps_.front();
    if (time_span_us == 0) {
        return 0.0f;
    }

    float fps = (frame_timestamps_.size() - 1) * 1000000.0f / time_span_us;
    return fps;
}

float PerformanceMonitor::CalculateAverageLatency() {
    if (latency_history_.empty()) {
        return 0.0f;
    }

    float sum = std::accumulate(latency_history_.begin(), latency_history_.end(), 0.0f);
    return sum / latency_history_.size();
}

void PerformanceMonitor::UpdateHistory(float fps, float latency_ms, float inference_ms) {
    // Add to history
    fps_history_.push_back(fps);
    latency_history_.push_back(latency_ms);
    inference_time_history_.push_back(inference_ms);

    // Maintain history size
    if (fps_history_.size() > PERF_HISTORY_SIZE) {
        fps_history_.pop_front();
    }
    if (latency_history_.size() > PERF_HISTORY_SIZE) {
        latency_history_.pop_front();
    }
    if (inference_time_history_.size() > PERF_HISTORY_SIZE) {
        inference_time_history_.pop_front();
    }
}
