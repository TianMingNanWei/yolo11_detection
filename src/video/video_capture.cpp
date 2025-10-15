/***********************************************************************************************************************
 * File Name    : video_capture.cpp
 * Description  : Video capture implementation
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#include "../../include/video/video_capture.h"

VideoCapture::VideoCapture()
    : source_type_(VideoSourceType::NONE),
      is_opened_(false),
      width_(0),
      height_(0),
      fps_(0.0) {
}

VideoCapture::~VideoCapture() {
    Close();
}

bool VideoCapture::Initialize(const AppConfig& config) {
    return Open(config.video_source, config.video_device);
}

bool VideoCapture::Open(VideoSourceType source_type, const std::string& source_path) {
    Close();

    source_type_ = source_type;
    source_path_ = source_path;

    bool success = false;

    switch (source_type_) {
        case VideoSourceType::CAMERA_USB:
        case VideoSourceType::CAMERA_CSI:
            success = InitCamera(source_path);
            break;

        case VideoSourceType::RTSP_STREAM:
            success = InitRTSP(source_path);
            break;

        case VideoSourceType::VIDEO_FILE:
            success = InitVideoFile(source_path);
            break;

        default:
            LOG_ERROR("Invalid video source type");
            return false;
    }

    if (success) {
        width_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH));
        height_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
        fps_ = capture_.get(cv::CAP_PROP_FPS);
        is_opened_ = true;

        LOG_INFO("Video capture opened: " + source_path +
                " (" + std::to_string(width_) + "x" + std::to_string(height_) +
                " @ " + std::to_string(fps_) + " FPS)");
    }

    return success;
}

void VideoCapture::Close() {
    if (is_opened_) {
        capture_.release();
        is_opened_ = false;
        LOG_INFO("Video capture closed");
    }
}

bool VideoCapture::Read(cv::Mat& frame) {
    if (!is_opened_) {
        return false;
    }

    bool success = capture_.read(frame);

    // For video files, loop back to beginning when reaching end
    if (!success && source_type_ == VideoSourceType::VIDEO_FILE) {
        Seek(0);
        success = capture_.read(frame);
    }

    return success;
}

int VideoCapture::GetWidth() const {
    return width_;
}

int VideoCapture::GetHeight() const {
    return height_;
}

double VideoCapture::GetFPS() const {
    return fps_;
}

bool VideoCapture::IsOpened() const {
    return is_opened_ && capture_.isOpened();
}

bool VideoCapture::SetResolution(int width, int height) {
    if (!is_opened_) {
        return false;
    }

    bool success = true;
    success &= capture_.set(cv::CAP_PROP_FRAME_WIDTH, width);
    success &= capture_.set(cv::CAP_PROP_FRAME_HEIGHT, height);

    if (success) {
        width_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH));
        height_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
        LOG_INFO("Resolution set to: " + std::to_string(width_) + "x" + std::to_string(height_));
    }

    return success;
}

bool VideoCapture::Seek(int frame_number) {
    if (!is_opened_ || source_type_ != VideoSourceType::VIDEO_FILE) {
        return false;
    }

    return capture_.set(cv::CAP_PROP_POS_FRAMES, frame_number);
}

int VideoCapture::GetFrameCount() const {
    if (!is_opened_ || source_type_ != VideoSourceType::VIDEO_FILE) {
        return 0;
    }

    return static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_COUNT));
}

int VideoCapture::GetFramePosition() const {
    if (!is_opened_) {
        return 0;
    }

    return static_cast<int>(capture_.get(cv::CAP_PROP_POS_FRAMES));
}

bool VideoCapture::InitCamera(const std::string& device_path) {
    LOG_INFO("Initializing camera: " + device_path);

    // Try to open camera with V4L2 backend
    int device_id = 0;

    // Extract device ID from path (e.g., /dev/video0 -> 0)
    if (device_path.find("/dev/video") != std::string::npos) {
        size_t pos = device_path.find_last_of("video") + 1;
        if (pos < device_path.length()) {
            device_id = std::stoi(device_path.substr(pos));
        }
    }

    // Try V4L2 backend first
    if (!capture_.open(device_id, cv::CAP_V4L2)) {
        LOG_WARNING("Failed to open with V4L2, trying default backend");
        if (!capture_.open(device_id)) {
            LOG_ERROR("Failed to open camera: " + device_path);
            return false;
        }
    }

    // Set camera properties
    capture_.set(cv::CAP_PROP_FRAME_WIDTH, DEFAULT_VIDEO_WIDTH);
    capture_.set(cv::CAP_PROP_FRAME_HEIGHT, DEFAULT_VIDEO_HEIGHT);
    capture_.set(cv::CAP_PROP_FPS, DEFAULT_VIDEO_FPS);

    // Enable auto-focus and auto-exposure if supported
    capture_.set(cv::CAP_PROP_AUTOFOCUS, 1);
    capture_.set(cv::CAP_PROP_AUTO_EXPOSURE, 1);

    return capture_.isOpened();
}

bool VideoCapture::InitRTSP(const std::string& rtsp_url) {
    LOG_INFO("Initializing RTSP stream: " + rtsp_url);

    // Try direct RTSP connection first
    if (capture_.open(rtsp_url, cv::CAP_FFMPEG)) {
        LOG_INFO("RTSP stream opened with FFMPEG backend");
        return true;
    }

    // Try GStreamer pipeline
    std::string gst_pipeline = BuildRTSPPipeline(rtsp_url);
    if (capture_.open(gst_pipeline, cv::CAP_GSTREAMER)) {
        LOG_INFO("RTSP stream opened with GStreamer pipeline");
        return true;
    }

    LOG_ERROR("Failed to open RTSP stream: " + rtsp_url);
    return false;
}

bool VideoCapture::InitVideoFile(const std::string& file_path) {
    LOG_INFO("Initializing video file: " + file_path);

    if (!capture_.open(file_path)) {
        LOG_ERROR("Failed to open video file: " + file_path);
        return false;
    }

    return true;
}

std::string VideoCapture::BuildRTSPPipeline(const std::string& rtsp_url) {
    // Build GStreamer pipeline for RTSP with low latency
    std::string pipeline =
        "rtspsrc location=" + rtsp_url + " latency=100 ! "
        "rtph264depay ! "
        "h264parse ! "
        "avdec_h264 ! "
        "videoconvert ! "
        "appsink sync=false";

    return pipeline;
}
