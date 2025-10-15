/***********************************************************************************************************************
 * File Name    : yolo11_engine.h
 * Description  : YOLO11 inference engine using DRP-AI accelerator
 * Version      : 1.0.0
 *
 * YOLO11 Output Format:
 *   - Single output tensor: [1, 84, 8400]
 *   - 84 channels: [x, y, w, h] + 80 class scores
 *   - 8400 anchors: 80x80 + 40x40 + 20x20 feature maps
 *   - No objectness score, just class scores
 ***********************************************************************************************************************/

#ifndef YOLO11_ENGINE_H
#define YOLO11_ENGINE_H

#include "../common.h"
#include "../config.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
#include <memory>

// Forward declarations
class MeraDrpRuntimeWrapper;
class PreRuntime;

class Yolo11Engine {
public:
    Yolo11Engine();
    ~Yolo11Engine();

    // Initialize engine with model directory
    bool Initialize(const std::string& model_dir, bool use_drpai = true);

    // Shutdown engine
    void Shutdown();

    // Run inference on input frame
    bool Inference(const cv::Mat& frame, std::vector<Detection>& detections,
                   float conf_threshold = YOLO11_CONF_THRESHOLD,
                   float nms_threshold = YOLO11_NMS_THRESHOLD);

    // Set confidence and NMS thresholds
    void SetThresholds(float conf_threshold, float nms_threshold);

    // Get class labels
    const std::vector<std::string>& GetClassLabels() const { return class_labels_; }

    // Get inference time (ms)
    float GetInferenceTime() const { return last_inference_time_ms_; }

    // Get preprocessing time (ms)
    float GetPreprocessTime() const { return last_preprocess_time_ms_; }

    // Get postprocessing time (ms)
    float GetPostprocessTime() const { return last_postprocess_time_ms_; }

    // Check if initialized
    bool IsInitialized() const { return is_initialized_; }

    // Get model info
    std::string GetModelInfo() const;

private:
    // Preprocessing
    bool Preprocess(const cv::Mat& frame);

    // Postprocessing for YOLO11 format
    std::vector<Detection> Postprocess(float* output_data,
                                       float conf_threshold,
                                       float nms_threshold);

    // Transpose output from [84, 8400] to [8400, 84] for easier processing
    void TransposeOutput(const float* src, float* dst, int rows, int cols);

    // Convert float16 to float32 (if needed)
    float Float16ToFloat32(uint16_t a);

    // Load class labels from file
    bool LoadLabels(const std::string& label_file);

    // DRP-AI runtime
    std::unique_ptr<MeraDrpRuntimeWrapper> runtime_;
    std::unique_ptr<PreRuntime> preprocess_runtime_;

    // Configuration
    std::string model_dir_;
    bool use_drpai_;
    bool is_initialized_;

    // Model parameters
    std::vector<std::string> class_labels_;
    int num_classes_;
    int input_width_;
    int input_height_;

    // YOLO11 architecture parameters
    int num_anchors_;           // Total number of anchors (8400)
    int output_channels_;       // Output channels (84)

    // Thresholds
    float conf_threshold_;
    float nms_threshold_;

    // Timing
    float last_inference_time_ms_;
    float last_preprocess_time_ms_;
    float last_postprocess_time_ms_;

    // Input/output buffers
    std::vector<float> input_buffer_;
    std::vector<float> output_buffer_;
    std::vector<float> transposed_output_; // Transposed for processing

    // Scale factors for coordinate conversion
    float scale_x_;
    float scale_y_;
    int offset_x_;
    int offset_y_;
    int padded_width_;
    int padded_height_;
};

#endif // YOLO11_ENGINE_H
