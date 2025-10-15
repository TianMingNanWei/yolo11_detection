/***********************************************************************************************************************
 * File Name    : config.h
 * Description  : Configuration file for YOLO11 Object Detection Application on RZ/V2H
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#ifndef CONFIG_H
#define CONFIG_H

#include <string>
#include <cstdint>

/***********************************************************************************************************************
 * YOLO11 Model Configuration
 ***********************************************************************************************************************/
// Model input/output dimensions
#define MODEL_INPUT_WIDTH       640
#define MODEL_INPUT_HEIGHT      640
#define MODEL_INPUT_CHANNELS    3
#define MODEL_NUM_CLASSES       80     // COCO dataset classes
#define MODEL_MAX_DETECTIONS    300    // YOLO11 can detect more objects

// YOLO11 specific parameters
// YOLO11 uses a single output tensor with shape [1, 84, 8400]
// Format: [batch, (x, y, w, h, conf, class0, class1, ..., class79), num_anchors]
#define YOLO11_NUM_OUTPUTS      1      // Single output tensor
#define YOLO11_OUTPUT_CHANNELS  84     // 4 (bbox) + 80 (classes)
#define YOLO11_NUM_ANCHORS      8400   // Total anchors (80x80 + 40x40 + 20x20 = 6400+1600+400)

// Detection thresholds
#define YOLO11_CONF_THRESHOLD   0.25f  // Lower threshold for YOLO11 (better recall)
#define YOLO11_NMS_THRESHOLD    0.45f  // NMS threshold

// YOLO11 output grid sizes (for 640x640 input)
#define YOLO11_GRID_SIZE_1      80     // First detection layer
#define YOLO11_GRID_SIZE_2      40     // Second detection layer
#define YOLO11_GRID_SIZE_3      20     // Third detection layer

/***********************************************************************************************************************
 * Video Input Configuration
 ***********************************************************************************************************************/
// Default video settings
#define DEFAULT_VIDEO_WIDTH     1280
#define DEFAULT_VIDEO_HEIGHT    720
#define DEFAULT_VIDEO_FPS       30

// Video source types
enum class VideoSourceType {
    CAMERA_USB,
    CAMERA_CSI,
    RTSP_STREAM,
    VIDEO_FILE,
    NONE
};

// V4L2 device paths
#define V4L2_USB_DEVICE         "/dev/video0"
#define V4L2_CSI_DEVICE         "/dev/video1"

/***********************************************************************************************************************
 * DRP-AI Configuration
 ***********************************************************************************************************************/
// DRP-AI frequency settings
// 1,2: 1GHz / 3: 630MHz / 4: 420MHz / 5: 315MHz
#define DRPAI_FREQ              2

// DRP-AI memory offset
#define DRPAI_MEM_OFFSET        0x00000000

// Model directory paths
#define MODEL_DIR_DEFAULT       "./models/yolo11n_drpai"
#define PREPROCESS_DIR_SUFFIX   "/preprocess"

/***********************************************************************************************************************
 * Threading Configuration
 ***********************************************************************************************************************/
// Frame buffer queue size
#define FRAME_QUEUE_SIZE        8

// Thread timeouts (seconds)
#define CAPTURE_THREAD_TIMEOUT  20
#define INFERENCE_THREAD_TIMEOUT 20
#define DISPLAY_THREAD_TIMEOUT  20
#define MONITOR_THREAD_TIMEOUT  60

/***********************************************************************************************************************
 * Performance Monitoring Configuration
 ***********************************************************************************************************************/
// Performance update interval (milliseconds)
#define PERF_UPDATE_INTERVAL    1000

// Performance history size for averaging
#define PERF_HISTORY_SIZE       30

/***********************************************************************************************************************
 * Web Server Configuration
 ***********************************************************************************************************************/
// Web server port
#define WEB_SERVER_PORT         "8080"

// Maximum upload file size (bytes) - 500MB
#define MAX_UPLOAD_SIZE         (500 * 1024 * 1024)

// MJPEG quality (1-100)
#define MJPEG_QUALITY           85

// MJPEG frame rate limit
#define MJPEG_MAX_FPS           30

// Static file directory
#define WEB_ROOT_DIR            "./web"

// Video upload directory
#define UPLOAD_DIR              "./uploads"

/***********************************************************************************************************************
 * Display Configuration
 ***********************************************************************************************************************/
// Detection box drawing
#define BOX_THICKNESS           2
#define BOX_TEXT_SCALE          0.6
#define BOX_TEXT_THICKNESS      2

// Text colors (BGR format)
#define TEXT_COLOR_WHITE        cv::Scalar(255, 255, 255)
#define TEXT_COLOR_BLACK        cv::Scalar(0, 0, 0)
#define TEXT_COLOR_RED          cv::Scalar(0, 0, 255)
#define TEXT_COLOR_GREEN        cv::Scalar(0, 255, 0)
#define TEXT_COLOR_BLUE         cv::Scalar(255, 0, 0)
#define TEXT_COLOR_YELLOW       cv::Scalar(0, 255, 255)

// Info overlay positions
#define INFO_TEXT_X             10
#define INFO_TEXT_Y_START       30
#define INFO_TEXT_LINE_HEIGHT   30

/***********************************************************************************************************************
 * Memory Configuration
 ***********************************************************************************************************************/
// Use contiguous memory allocation for DRP-AI
#define USE_CMA_MEMORY          1

// Memory alignment for DMA buffers
#define DMA_BUFFER_ALIGN        64

/***********************************************************************************************************************
 * Logging Configuration
 ***********************************************************************************************************************/
// Log levels
enum class LogLevel {
    DEBUG,
    INFO,
    WARNING,
    ERROR,
    FATAL
};

// Default log level
#define DEFAULT_LOG_LEVEL       LogLevel::INFO

// Log output file
#define LOG_FILE_PATH           "./yolo11_detection.log"

/***********************************************************************************************************************
 * Application Configuration Structure
 ***********************************************************************************************************************/
struct AppConfig {
    // Video input
    VideoSourceType video_source = VideoSourceType::CAMERA_USB;
    std::string video_device = V4L2_USB_DEVICE;
    std::string rtsp_url = "";
    std::string video_file = "";
    int video_width = DEFAULT_VIDEO_WIDTH;
    int video_height = DEFAULT_VIDEO_HEIGHT;

    // Model
    std::string model_dir = MODEL_DIR_DEFAULT;
    bool use_drpai = true;
    float conf_threshold = YOLO11_CONF_THRESHOLD;
    float nms_threshold = YOLO11_NMS_THRESHOLD;

    // Recording
    bool save_video = false;
    std::string output_video_path = "./output.mp4";

    // Web server
    int web_port = 8080;
    bool enable_web = true;

    // Performance
    bool show_fps = true;
    bool show_latency = true;

    // Logging
    LogLevel log_level = DEFAULT_LOG_LEVEL;
    bool log_to_file = false;
};

#endif // CONFIG_H
