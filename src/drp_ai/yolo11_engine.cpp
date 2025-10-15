/***********************************************************************************************************************
 * File Name    : yolo11_engine.cpp
 * Description  : YOLO11 inference engine implementation
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#include "../../include/drp_ai/yolo11_engine.h"
#include "MeraDrpRuntimeWrapper.h"
#include "PreRuntime.h"
#include <builtin_fp16.h>
#include <algorithm>
#include <fstream>
#include <cstring>

Yolo11Engine::Yolo11Engine()
    : use_drpai_(true),
      is_initialized_(false),
      num_classes_(MODEL_NUM_CLASSES),
      input_width_(MODEL_INPUT_WIDTH),
      input_height_(MODEL_INPUT_HEIGHT),
      num_anchors_(YOLO11_NUM_ANCHORS),
      output_channels_(YOLO11_OUTPUT_CHANNELS),
      conf_threshold_(YOLO11_CONF_THRESHOLD),
      nms_threshold_(YOLO11_NMS_THRESHOLD),
      last_inference_time_ms_(0.0f),
      last_preprocess_time_ms_(0.0f),
      last_postprocess_time_ms_(0.0f),
      scale_x_(1.0f),
      scale_y_(1.0f),
      offset_x_(0),
      offset_y_(0),
      padded_width_(MODEL_INPUT_WIDTH),
      padded_height_(MODEL_INPUT_HEIGHT) {
}

Yolo11Engine::~Yolo11Engine() {
    Shutdown();
}

bool Yolo11Engine::Initialize(const std::string& model_dir, bool use_drpai) {
    LOG_INFO("Initializing YOLO11 Engine...");

    model_dir_ = model_dir;
    use_drpai_ = use_drpai;

    // Load class labels
    std::string label_file = model_dir_ + "/labels.txt";
    if (!LoadLabels(label_file)) {
        LOG_WARNING("Failed to load labels from " + label_file + ", using default COCO labels");
        // Use default COCO class count
        class_labels_.resize(num_classes_);
        for (int i = 0; i < num_classes_; ++i) {
            class_labels_[i] = "class_" + std::to_string(i);
        }
    }

    num_classes_ = class_labels_.size();

    // Initialize DRP-AI runtime
    if (use_drpai_) {
        try {
            runtime_ = std::make_unique<MeraDrpRuntimeWrapper>();

            // Load model
            LOG_INFO("Loading DRP-AI model from: " + model_dir_);
            bool loaded = runtime_->LoadModel(model_dir_, DRPAI_MEM_OFFSET);

            if (!loaded) {
                LOG_ERROR("Failed to load DRP-AI model");
                return false;
            }

            LOG_INFO("DRP-AI model loaded successfully");

        } catch (const std::exception& e) {
            LOG_ERROR("Exception during DRP-AI initialization: " + std::string(e.what()));
            return false;
        }
    }

    // Initialize preprocessing runtime
    std::string preprocess_dir = model_dir_ + PREPROCESS_DIR_SUFFIX;
    try {
        preprocess_runtime_ = std::make_unique<PreRuntime>();
        // Load preprocessing model if exists
    } catch (const std::exception& e) {
        LOG_WARNING("Preprocessing runtime initialization failed: " + std::string(e.what()));
    }

    // Allocate input buffer
    size_t input_size = input_width_ * input_height_ * MODEL_INPUT_CHANNELS;
    input_buffer_.resize(input_size);

    // Allocate output buffer for YOLO11
    // Output shape: [1, 84, 8400]
    size_t output_size = output_channels_ * num_anchors_;
    output_buffer_.resize(output_size);
    transposed_output_.resize(output_size);

    is_initialized_ = true;

    LOG_INFO("YOLO11 Engine initialized successfully");
    LOG_INFO("  Model input: " + std::to_string(input_width_) + "x" + std::to_string(input_height_));
    LOG_INFO("  Output shape: [1, " + std::to_string(output_channels_) + ", " + std::to_string(num_anchors_) + "]");
    LOG_INFO("  Classes: " + std::to_string(num_classes_));

    return true;
}

void Yolo11Engine::Shutdown() {
    if (!is_initialized_) return;

    LOG_INFO("Shutting down YOLO11 Engine...");

    runtime_.reset();
    preprocess_runtime_.reset();

    input_buffer_.clear();
    output_buffer_.clear();
    transposed_output_.clear();

    is_initialized_ = false;
}

bool Yolo11Engine::Inference(const cv::Mat& frame, std::vector<Detection>& detections,
                             float conf_threshold, float nms_threshold) {
    if (!is_initialized_) {
        LOG_ERROR("Engine not initialized");
        return false;
    }

    uint64_t start_time = GetCurrentTimeMicroseconds();

    // Preprocessing
    if (!Preprocess(frame)) {
        LOG_ERROR("Preprocessing failed");
        return false;
    }

    uint64_t preprocess_end = GetCurrentTimeMicroseconds();
    last_preprocess_time_ms_ = GetTimeDiffMs(start_time, preprocess_end);

    // Inference
    if (use_drpai_ && runtime_) {
        try {
            // Set input data
            runtime_->SetInput(0, input_buffer_.data());

            // Run inference with specified frequency
            runtime_->Run(DRPAI_FREQ);

            // Get output
            auto [datatype, output_ptr, output_size] = runtime_->GetOutput(0);

            // Copy output data
            if (datatype == InOutDataType::FLOAT32) {
                float* float_ptr = static_cast<float*>(output_ptr);
                std::copy(float_ptr, float_ptr + std::min(output_size, (int64_t)output_buffer_.size()),
                         output_buffer_.begin());
            } else if (datatype == InOutDataType::FLOAT16) {
                uint16_t* fp16_ptr = static_cast<uint16_t*>(output_ptr);
                size_t copy_size = std::min((size_t)output_size, output_buffer_.size());
                for (size_t i = 0; i < copy_size; ++i) {
                    output_buffer_[i] = Float16ToFloat32(fp16_ptr[i]);
                }
            }

        } catch (const std::exception& e) {
            LOG_ERROR("DRP-AI inference failed: " + std::string(e.what()));
            return false;
        }
    }

    uint64_t inference_end = GetCurrentTimeMicroseconds();
    last_inference_time_ms_ = GetTimeDiffMs(preprocess_end, inference_end);

    // Postprocessing
    detections = Postprocess(output_buffer_.data(), conf_threshold, nms_threshold);

    uint64_t postprocess_end = GetCurrentTimeMicroseconds();
    last_postprocess_time_ms_ = GetTimeDiffMs(inference_end, postprocess_end);

    return true;
}

bool Yolo11Engine::Preprocess(const cv::Mat& frame) {
    if (frame.empty()) {
        return false;
    }

    // Calculate letterbox padding to maintain aspect ratio
    float scale = std::min(
        static_cast<float>(input_width_) / frame.cols,
        static_cast<float>(input_height_) / frame.rows
    );

    int new_width = static_cast<int>(frame.cols * scale);
    int new_height = static_cast<int>(frame.rows * scale);

    // Store scale factors for postprocessing
    scale_x_ = static_cast<float>(frame.cols) / new_width;
    scale_y_ = static_cast<float>(frame.rows) / new_height;

    offset_x_ = (input_width_ - new_width) / 2;
    offset_y_ = (input_height_ - new_height) / 2;

    padded_width_ = new_width;
    padded_height_ = new_height;

    // Resize frame
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(new_width, new_height), 0, 0, cv::INTER_LINEAR);

    // Create letterboxed image with gray padding
    cv::Mat letterbox = cv::Mat::zeros(input_height_, input_width_, CV_8UC3);
    letterbox.setTo(cv::Scalar(114, 114, 114)); // Gray padding

    cv::Rect roi(offset_x_, offset_y_, new_width, new_height);
    resized.copyTo(letterbox(roi));

    // Convert BGR to RGB
    cv::Mat rgb;
    cv::cvtColor(letterbox, rgb, cv::COLOR_BGR2RGB);

    // Convert to float and normalize to [0, 1]
    rgb.convertTo(rgb, CV_32FC3, 1.0 / 255.0);

    // Convert HWC to CHW format
    std::vector<cv::Mat> channels(3);
    cv::split(rgb, channels);

    int channel_size = input_width_ * input_height_;
    for (int c = 0; c < 3; ++c) {
        std::memcpy(input_buffer_.data() + c * channel_size,
                   channels[c].data,
                   channel_size * sizeof(float));
    }

    return true;
}

void Yolo11Engine::TransposeOutput(const float* src, float* dst, int rows, int cols) {
    // Transpose from [rows, cols] to [cols, rows]
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            dst[j * rows + i] = src[i * cols + j];
        }
    }
}

std::vector<Detection> Yolo11Engine::Postprocess(float* output_data,
                                                  float conf_threshold,
                                                  float nms_threshold) {
    std::vector<Detection> all_detections;

    // YOLO11 output format: [1, 84, 8400]
    // We need to process it as [8400, 84] for each anchor
    // Transpose: [84, 8400] -> [8400, 84]
    TransposeOutput(output_data, transposed_output_.data(), output_channels_, num_anchors_);

    // Process each anchor
    for (int i = 0; i < num_anchors_; ++i) {
        const float* anchor_data = transposed_output_.data() + i * output_channels_;

        // Extract bbox coordinates (center format)
        float cx = anchor_data[0];
        float cy = anchor_data[1];
        float w = anchor_data[2];
        float h = anchor_data[3];

        // Find best class and its score
        int best_class = 0;
        float best_score = anchor_data[4]; // First class score

        for (int c = 1; c < num_classes_; ++c) {
            float score = anchor_data[4 + c];
            if (score > best_score) {
                best_score = score;
                best_class = c;
            }
        }

        // Filter by confidence threshold
        if (best_score < conf_threshold) {
            continue;
        }

        // Convert from center format to corner format
        // And apply letterbox inverse transformation
        float x1 = (cx - w / 2.0f - offset_x_) * scale_x_;
        float y1 = (cy - h / 2.0f - offset_y_) * scale_y_;
        float x2 = (cx + w / 2.0f - offset_x_) * scale_x_;
        float y2 = (cy + h / 2.0f - offset_y_) * scale_y_;

        // Clamp to valid range
        x1 = Clamp(x1, 0.0f, 10000.0f);
        y1 = Clamp(y1, 0.0f, 10000.0f);
        x2 = Clamp(x2, 0.0f, 10000.0f);
        y2 = Clamp(y2, 0.0f, 10000.0f);

        if (x2 <= x1 || y2 <= y1) continue;

        cv::Rect bbox(
            static_cast<int>(x1),
            static_cast<int>(y1),
            static_cast<int>(x2 - x1),
            static_cast<int>(y2 - y1)
        );

        std::string class_name = best_class < static_cast<int>(class_labels_.size()) ?
                                class_labels_[best_class] : "unknown";

        all_detections.emplace_back(best_class, class_name, best_score, bbox);
    }

    // Apply NMS
    std::vector<Detection> nms_detections = ApplyNMS(all_detections, nms_threshold);

    return nms_detections;
}

void Yolo11Engine::SetThresholds(float conf_threshold, float nms_threshold) {
    conf_threshold_ = conf_threshold;
    nms_threshold_ = nms_threshold;
}

float Yolo11Engine::Float16ToFloat32(uint16_t a) {
    return __extendXfYf2__<uint16_t, uint16_t, 10, float, uint32_t, 23>(a);
}

bool Yolo11Engine::LoadLabels(const std::string& label_file) {
    class_labels_ = LoadClassLabels(label_file);
    return !class_labels_.empty();
}

std::string Yolo11Engine::GetModelInfo() const {
    std::string info = "YOLO11 Model Information:\n";
    info += "  Input size: " + std::to_string(input_width_) + "x" + std::to_string(input_height_) + "\n";
    info += "  Output shape: [1, " + std::to_string(output_channels_) + ", " + std::to_string(num_anchors_) + "]\n";
    info += "  Number of classes: " + std::to_string(num_classes_) + "\n";
    info += "  Confidence threshold: " + std::to_string(conf_threshold_) + "\n";
    info += "  NMS threshold: " + std::to_string(nms_threshold_) + "\n";
    info += "  DRP-AI enabled: " + std::string(use_drpai_ ? "Yes" : "No");
    return info;
}
