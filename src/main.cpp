/***********************************************************************************************************************
 * File Name    : main.cpp
 * Description  : Main application for YOLO26 Object Detection on RZ/V2H
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#include "../include/config.h"
#include "../include/common.h"
#include "../include/drp_ai/yolo11_engine.h"
#include "../include/video/video_capture.h"
#include "../include/performance/performance_monitor.h"
#include "../include/threading/frame_queue.h"

#include <opencv2/opencv.hpp>
#include <pthread.h>
#include <signal.h>
#include <atomic>
#include <memory>
#include <chrono>
#include <thread>

/***********************************************************************************************************************
 * Global Variables
 ***********************************************************************************************************************/
static std::atomic<bool> g_app_running{true};
static std::atomic<bool> g_capture_running{false};
static std::atomic<bool> g_inference_running{false};
static std::atomic<bool> g_display_running{false};

static AppConfig g_config;
static std::shared_ptr<Yolo11Engine> g_yolo_engine;
static std::shared_ptr<VideoCapture> g_video_capture;
static std::shared_ptr<PerformanceMonitor> g_perf_monitor;

// Frame queues
static FrameQueue g_capture_queue(FRAME_QUEUE_SIZE);
static FrameQueue g_inference_queue(FRAME_QUEUE_SIZE);
static FrameQueue g_display_queue(FRAME_QUEUE_SIZE);

// Thread handles
static pthread_t g_capture_thread;
static pthread_t g_inference_thread;
static pthread_t g_display_thread;

// Frame counter
static std::atomic<uint32_t> g_frame_counter{0};

/***********************************************************************************************************************
 * Signal Handler
 ***********************************************************************************************************************/
void SignalHandler(int signal) {
    LOG_INFO("Received signal " + std::to_string(signal) + ", shutting down...");
    g_app_running.store(false);
}

/***********************************************************************************************************************
 * Draw Detections on Frame
 ***********************************************************************************************************************/
void DrawDetections(cv::Mat& frame, const std::vector<Detection>& detections) {
    for (const auto& det : detections) {
        // Draw bounding box
        cv::Scalar color = GetClassColor(det.class_id);
        cv::rectangle(frame, det.bbox, color, BOX_THICKNESS);

        // Prepare label text
        std::string label = det.class_name + " " +
                           std::to_string(static_cast<int>(det.confidence * 100)) + "%";

        // Calculate text size
        int baseline = 0;
        cv::Size text_size = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                             BOX_TEXT_SCALE, BOX_TEXT_THICKNESS, &baseline);

        // Draw label background
        cv::Point label_pos(det.bbox.x, det.bbox.y - text_size.height - 5);
        if (label_pos.y < 0) label_pos.y = det.bbox.y + text_size.height + 5;

        cv::rectangle(frame,
                     label_pos,
                     cv::Point(label_pos.x + text_size.width, label_pos.y + text_size.height + baseline),
                     color, cv::FILLED);

        // Draw label text
        cv::putText(frame, label,
                   cv::Point(label_pos.x, label_pos.y + text_size.height),
                   cv::FONT_HERSHEY_SIMPLEX, BOX_TEXT_SCALE,
                   TEXT_COLOR_WHITE, BOX_TEXT_THICKNESS);
    }
}

/***********************************************************************************************************************
 * Draw Performance Info
 ***********************************************************************************************************************/
void DrawPerformanceInfo(cv::Mat& frame, const PerformanceStats& stats) {
    int y_pos = INFO_TEXT_Y_START;

    // FPS
    std::string fps_text = "FPS: " + std::to_string(static_cast<int>(stats.fps));
    cv::putText(frame, fps_text, cv::Point(INFO_TEXT_X, y_pos),
               cv::FONT_HERSHEY_SIMPLEX, BOX_TEXT_SCALE, TEXT_COLOR_GREEN, BOX_TEXT_THICKNESS);
    y_pos += INFO_TEXT_LINE_HEIGHT;

    // Latency
    std::string latency_text = "Latency: " + std::to_string(static_cast<int>(stats.latency_ms)) + " ms";
    cv::putText(frame, latency_text, cv::Point(INFO_TEXT_X, y_pos),
               cv::FONT_HERSHEY_SIMPLEX, BOX_TEXT_SCALE, TEXT_COLOR_GREEN, BOX_TEXT_THICKNESS);
    y_pos += INFO_TEXT_LINE_HEIGHT;

    // Inference time
    std::string inf_text = "Inference: " + std::to_string(static_cast<int>(stats.inference_time_ms)) + " ms";
    cv::putText(frame, inf_text, cv::Point(INFO_TEXT_X, y_pos),
               cv::FONT_HERSHEY_SIMPLEX, BOX_TEXT_SCALE, TEXT_COLOR_GREEN, BOX_TEXT_THICKNESS);
    y_pos += INFO_TEXT_LINE_HEIGHT;

    // Detection count
    std::string det_text = "Detections: " + std::to_string(stats.detection_count);
    cv::putText(frame, det_text, cv::Point(INFO_TEXT_X, y_pos),
               cv::FONT_HERSHEY_SIMPLEX, BOX_TEXT_SCALE, TEXT_COLOR_GREEN, BOX_TEXT_THICKNESS);
    y_pos += INFO_TEXT_LINE_HEIGHT;

    // Frames processed
    std::string frames_text = "Frames: " + std::to_string(stats.frames_processed);
    cv::putText(frame, frames_text, cv::Point(INFO_TEXT_X, y_pos),
               cv::FONT_HERSHEY_SIMPLEX, BOX_TEXT_SCALE, TEXT_COLOR_BLUE, BOX_TEXT_THICKNESS);
}

/***********************************************************************************************************************
 * Video Capture Thread
 ***********************************************************************************************************************/
void* CaptureThreadFunc(void* arg) {
    LOG_INFO("Capture thread started");
    g_capture_running.store(true);

    while (g_app_running.load() && g_capture_running.load()) {
        auto frame_data = std::make_shared<FrameData>();

        // Capture frame
        frame_data->timestamp_capture = GetCurrentTimeMicroseconds();

        if (!g_video_capture->Read(frame_data->frame)) {
            LOG_WARNING("Failed to read frame from video source");
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }

        frame_data->frame_id = g_frame_counter.fetch_add(1);

        // Push to inference queue
        if (!g_capture_queue.TryPush(frame_data)) {
            g_perf_monitor->RecordFrameDrop();
            LOG_WARNING("Capture queue full, dropping frame " + std::to_string(frame_data->frame_id));
        }

        // Small delay to control frame rate
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    g_capture_running.store(false);
    LOG_INFO("Capture thread stopped");
    return nullptr;
}

/***********************************************************************************************************************
 * Inference Thread
 ***********************************************************************************************************************/
void* InferenceThreadFunc(void* arg) {
    LOG_INFO("Inference thread started");
    g_inference_running.store(true);

    while (g_app_running.load() && g_inference_running.load()) {
        std::shared_ptr<FrameData> frame_data;

        // Get frame from capture queue
        if (!g_capture_queue.Pop(frame_data, 1000)) {
            continue;
        }

        // Run inference
        frame_data->timestamp_inference_start = GetCurrentTimeMicroseconds();

        bool success = g_yolo_engine->Inference(frame_data->frame, frame_data->detections,
                                               g_config.conf_threshold, g_config.nms_threshold);

        frame_data->timestamp_inference_end = GetCurrentTimeMicroseconds();
        frame_data->processed = success;

        if (!success) {
            LOG_WARNING("Inference failed for frame " + std::to_string(frame_data->frame_id));
        }

        // Push to display queue
        if (!g_inference_queue.TryPush(frame_data)) {
            g_perf_monitor->RecordFrameDrop();
            LOG_WARNING("Inference queue full, dropping frame " + std::to_string(frame_data->frame_id));
        }
    }

    g_inference_running.store(false);
    LOG_INFO("Inference thread stopped");
    return nullptr;
}

/***********************************************************************************************************************
 * Display Thread
 ***********************************************************************************************************************/
void* DisplayThreadFunc(void* arg) {
    LOG_INFO("Display thread started");
    g_display_running.store(true);

    cv::VideoWriter video_writer;
    if (g_config.save_video) {
        int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
        video_writer.open(g_config.output_video_path, fourcc, 30.0,
                         cv::Size(g_video_capture->GetWidth(), g_video_capture->GetHeight()));
    }

    while (g_app_running.load() && g_display_running.load()) {
        std::shared_ptr<FrameData> frame_data;

        // Get frame from inference queue
        if (!g_inference_queue.Pop(frame_data, 1000)) {
            continue;
        }

        frame_data->timestamp_display = GetCurrentTimeMicroseconds();

        // Draw detections
        if (frame_data->processed && !frame_data->detections.empty()) {
            DrawDetections(frame_data->frame, frame_data->detections);
        }

        // Draw performance info
        PerformanceStats stats = g_perf_monitor->GetStats();
        DrawPerformanceInfo(frame_data->frame, stats);

        // Update performance monitor
        g_perf_monitor->UpdateMetrics(*frame_data);

        // Display frame
        cv::imshow("YOLO11 Detection", frame_data->frame);

        // Save to video if enabled
        if (g_config.save_video && video_writer.isOpened()) {
            video_writer.write(frame_data->frame);
        }

        // Check for key press (ESC to exit)
        int key = cv::waitKey(1);
        if (key == 27) { // ESC key
            LOG_INFO("ESC key pressed, stopping application");
            g_app_running.store(false);
            break;
        }
    }

    if (video_writer.isOpened()) {
        video_writer.release();
        LOG_INFO("Video saved to: " + g_config.output_video_path);
    }

    g_display_running.store(false);
    LOG_INFO("Display thread stopped");
    return nullptr;
}

/***********************************************************************************************************************
 * Initialize Application
 ***********************************************************************************************************************/
bool InitializeApplication(const AppConfig& config) {
    g_config = config;

    LOG_INFO("=== YOLO11 Object Detection Application ===");
    LOG_INFO("Initializing...");

    // Create instances
    g_yolo_engine = std::make_shared<Yolo11Engine>();
    g_video_capture = std::make_shared<VideoCapture>();
    g_perf_monitor = std::make_shared<PerformanceMonitor>();

    // Initialize YOLO engine
    if (!g_yolo_engine->Initialize(g_config.model_dir, g_config.use_drpai)) {
        LOG_ERROR("Failed to initialize YOLO engine");
        return false;
    }

    // Initialize video capture
    if (!g_video_capture->Initialize(g_config)) {
        LOG_ERROR("Failed to initialize video capture");
        return false;
    }

    // Start performance monitoring
    g_perf_monitor->Start();

    LOG_INFO("Application initialized successfully");
    return true;
}

/***********************************************************************************************************************
 * Start Processing Threads
 ***********************************************************************************************************************/
bool StartThreads() {
    LOG_INFO("Starting processing threads...");

    // Create capture thread
    if (pthread_create(&g_capture_thread, nullptr, CaptureThreadFunc, nullptr) != 0) {
        LOG_ERROR("Failed to create capture thread");
        return false;
    }

    // Create inference thread
    if (pthread_create(&g_inference_thread, nullptr, InferenceThreadFunc, nullptr) != 0) {
        LOG_ERROR("Failed to create inference thread");
        return false;
    }

    // Create display thread
    if (pthread_create(&g_display_thread, nullptr, DisplayThreadFunc, nullptr) != 0) {
        LOG_ERROR("Failed to create display thread");
        return false;
    }

    LOG_INFO("All threads started");
    return true;
}

/***********************************************************************************************************************
 * Stop Threads
 ***********************************************************************************************************************/
void StopThreads() {
    LOG_INFO("Stopping threads...");

    // Signal threads to stop
    g_capture_running.store(false);
    g_inference_running.store(false);
    g_display_running.store(false);

    // Close queues to unblock waiting threads
    g_capture_queue.Close();
    g_inference_queue.Close();
    g_display_queue.Close();

    // Wait for threads to finish
    if (g_capture_thread) {
        pthread_join(g_capture_thread, nullptr);
    }
    if (g_inference_thread) {
        pthread_join(g_inference_thread, nullptr);
    }
    if (g_display_thread) {
        pthread_join(g_display_thread, nullptr);
    }

    LOG_INFO("All threads stopped");
}

/***********************************************************************************************************************
 * Main Function
 ***********************************************************************************************************************/
int main(int argc, char* argv[]) {
    // Setup signal handlers
    signal(SIGINT, SignalHandler);
    signal(SIGTERM, SignalHandler);

    // Default configuration
    AppConfig config;
    config.video_source = VideoSourceType::CAMERA_USB;
    config.video_device = V4L2_USB_DEVICE;
    config.model_dir = MODEL_DIR_DEFAULT;
    config.use_drpai = true;
    config.save_video = false;

    // Parse command line arguments (simplified)
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--rtsp" && i + 1 < argc) {
            config.video_source = VideoSourceType::RTSP_STREAM;
            config.video_device = argv[++i];
        } else if (arg == "--file" && i + 1 < argc) {
            config.video_source = VideoSourceType::VIDEO_FILE;
            config.video_device = argv[++i];
        } else if (arg == "--model" && i + 1 < argc) {
            config.model_dir = argv[++i];
        } else if (arg == "--save") {
            config.save_video = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                config.output_video_path = argv[++i];
            }
        } else if (arg == "--help") {
            std::cout << "Usage: " << argv[0] << " [options]\n"
                     << "Options:\n"
                     << "  --rtsp URL      Use RTSP stream\n"
                     << "  --file PATH     Use video file\n"
                     << "  --model DIR     Model directory path\n"
                     << "  --save [PATH]   Save output video\n"
                     << "  --help          Show this help\n";
            return 0;
        }
    }

    // Initialize application
    if (!InitializeApplication(config)) {
        LOG_ERROR("Application initialization failed");
        return 1;
    }

    // Start processing threads
    if (!StartThreads()) {
        LOG_ERROR("Failed to start threads");
        return 1;
    }

    LOG_INFO("Application running. Press ESC in window or Ctrl+C to exit.");

    // Main loop - just wait for shutdown signal
    while (g_app_running.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));

        // Print statistics periodically
        static auto last_stats_time = std::chrono::steady_clock::now();
        auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::seconds>(now - last_stats_time).count() >= 5) {
            PerformanceStats stats = g_perf_monitor->GetStats();
            LOG_INFO("Performance: FPS=" + std::to_string(stats.fps) +
                    ", Latency=" + std::to_string(stats.latency_ms) + "ms" +
                    ", Frames=" + std::to_string(stats.frames_processed) +
                    ", Dropped=" + std::to_string(stats.frames_dropped));
            last_stats_time = now;
        }
    }

    // Cleanup
    StopThreads();

    g_perf_monitor->Stop();
    g_video_capture->Close();
    g_yolo_engine->Shutdown();

    cv::destroyAllWindows();

    LOG_INFO("Application terminated");
    return 0;
}
