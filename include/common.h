/***********************************************************************************************************************
 * File Name    : common.h
 * Description  : Common definitions and utilities for YOLO26 Detection Application
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#ifndef COMMON_H
#define COMMON_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <memory>
#include <cstdint>
#include <chrono>

/***********************************************************************************************************************
 * Detection Result Structure
 ***********************************************************************************************************************/
struct Detection {
    int class_id;                    // Class ID
    std::string class_name;          // Class name
    float confidence;                // Detection confidence [0-1]
    cv::Rect bbox;                   // Bounding box (x, y, width, height)

    Detection() : class_id(-1), confidence(0.0f) {}

    Detection(int id, const std::string& name, float conf, const cv::Rect& box)
        : class_id(id), class_name(name), confidence(conf), bbox(box) {}
};

/***********************************************************************************************************************
 * Frame Data Structure
 ***********************************************************************************************************************/
struct FrameData {
    cv::Mat frame;                               // Image frame
    std::vector<Detection> detections;           // Detection results
    uint64_t timestamp_capture;                  // Capture timestamp (microseconds)
    uint64_t timestamp_inference_start;          // Inference start timestamp
    uint64_t timestamp_inference_end;            // Inference end timestamp
    uint64_t timestamp_display;                  // Display timestamp
    uint32_t frame_id;                           // Frame sequence number
    bool processed;                              // Processing status

    FrameData() : timestamp_capture(0), timestamp_inference_start(0),
                  timestamp_inference_end(0), timestamp_display(0),
                  frame_id(0), processed(false) {}
};

/***********************************************************************************************************************
 * Performance Statistics Structure
 ***********************************************************************************************************************/
struct PerformanceStats {
    float fps;                       // Frames per second
    float latency_ms;                // End-to-end latency (ms)
    float inference_time_ms;         // Inference time (ms)
    float preprocess_time_ms;        // Preprocessing time (ms)
    float postprocess_time_ms;       // Postprocessing time (ms)
    uint64_t frames_processed;       // Total frames processed
    uint64_t frames_dropped;         // Total frames dropped
    uint32_t detection_count;        // Number of detections in current frame

    PerformanceStats() : fps(0.0f), latency_ms(0.0f), inference_time_ms(0.0f),
                        preprocess_time_ms(0.0f), postprocess_time_ms(0.0f),
                        frames_processed(0), frames_dropped(0), detection_count(0) {}
};

/***********************************************************************************************************************
 * Utility Functions
 ***********************************************************************************************************************/

// Get current timestamp in microseconds
inline uint64_t GetCurrentTimeMicroseconds() {
    auto now = std::chrono::high_resolution_clock::now();
    auto micros = std::chrono::time_since_epoch(now).count() / 1000;
    return static_cast<uint64_t>(micros);
}

// Get current timestamp in milliseconds
inline uint64_t GetCurrentTimeMilliseconds() {
    return GetCurrentTimeMicroseconds() / 1000;
}

// Calculate time difference in milliseconds
inline float GetTimeDiffMs(uint64_t start_us, uint64_t end_us) {
    return static_cast<float>(end_us - start_us) / 1000.0f;
}

// Clamp value between min and max
template<typename T>
inline T Clamp(T value, T min_val, T max_val) {
    return std::max(min_val, std::min(value, max_val));
}

// Calculate IoU (Intersection over Union) between two rectangles
inline float CalculateIoU(const cv::Rect& box1, const cv::Rect& box2) {
    int x1 = std::max(box1.x, box2.x);
    int y1 = std::max(box1.y, box2.y);
    int x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    int y2 = std::min(box1.y + box1.height, box2.y + box2.height);

    int intersection_area = std::max(0, x2 - x1) * std::max(0, y2 - y1);
    int box1_area = box1.width * box1.height;
    int box2_area = box2.width * box2.height;
    int union_area = box1_area + box2_area - intersection_area;

    return union_area > 0 ? static_cast<float>(intersection_area) / union_area : 0.0f;
}

// Non-Maximum Suppression
inline std::vector<Detection> ApplyNMS(const std::vector<Detection>& detections, float nms_threshold) {
    std::vector<Detection> result;
    std::vector<Detection> sorted_detections = detections;

    // Sort by confidence (descending)
    std::sort(sorted_detections.begin(), sorted_detections.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });

    std::vector<bool> suppressed(sorted_detections.size(), false);

    for (size_t i = 0; i < sorted_detections.size(); ++i) {
        if (suppressed[i]) continue;

        result.push_back(sorted_detections[i]);

        for (size_t j = i + 1; j < sorted_detections.size(); ++j) {
            if (suppressed[j]) continue;

            // Only apply NMS to same class
            if (sorted_detections[i].class_id != sorted_detections[j].class_id) continue;

            float iou = CalculateIoU(sorted_detections[i].bbox, sorted_detections[j].bbox);
            if (iou > nms_threshold) {
                suppressed[j] = true;
            }
        }
    }

    return result;
}

// Load class labels from file
inline std::vector<std::string> LoadClassLabels(const std::string& label_file) {
    std::vector<std::string> labels;
    std::ifstream file(label_file);

    if (!file.is_open()) {
        return labels;
    }

    std::string line;
    while (std::getline(file, line)) {
        // Remove trailing whitespace
        line.erase(line.find_last_not_of(" \n\r\t") + 1);
        if (!line.empty()) {
            labels.push_back(line);
        }
    }

    return labels;
}

// Generate random color for class visualization
inline cv::Scalar GetClassColor(int class_id) {
    // Use deterministic random color based on class ID
    unsigned int seed = class_id * 12345;
    int r = (seed * 9301 + 49297) % 256;
    int g = (seed * 4567 + 29123) % 256;
    int b = (seed * 7919 + 13579) % 256;
    return cv::Scalar(b, g, r);
}

/***********************************************************************************************************************
 * Logging Macros
 ***********************************************************************************************************************/
#include <iostream>
#include <sstream>

#define LOG_DEBUG(msg)   LogMessage(LogLevel::DEBUG, __FILE__, __LINE__, msg)
#define LOG_INFO(msg)    LogMessage(LogLevel::INFO, __FILE__, __LINE__, msg)
#define LOG_WARNING(msg) LogMessage(LogLevel::WARNING, __FILE__, __LINE__, msg)
#define LOG_ERROR(msg)   LogMessage(LogLevel::ERROR, __FILE__, __LINE__, msg)
#define LOG_FATAL(msg)   LogMessage(LogLevel::FATAL, __FILE__, __LINE__, msg)

inline void LogMessage(LogLevel level, const char* file, int line, const std::string& msg) {
    const char* level_str[] = {"DEBUG", "INFO", "WARNING", "ERROR", "FATAL"};
    std::ostringstream oss;

    auto now = std::chrono::system_clock::now();
    auto time_t = std::chrono::system_clock::to_time_t(now);
    char time_buf[64];
    strftime(time_buf, sizeof(time_buf), "%Y-%m-%d %H:%M:%S", localtime(&time_t));

    oss << "[" << time_buf << "] "
        << "[" << level_str[static_cast<int>(level)] << "] "
        << file << ":" << line << " - "
        << msg;

    if (level >= LogLevel::ERROR) {
        std::cerr << oss.str() << std::endl;
    } else {
        std::cout << oss.str() << std::endl;
    }
}

#endif // COMMON_H
