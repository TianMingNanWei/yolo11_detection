/***********************************************************************************************************************
 * File Name    : video_capture.h
 * Description  : Unified video capture interface supporting camera, RTSP, and file input
 * Version      : 1.0.0
 ***********************************************************************************************************************/

#ifndef VIDEO_CAPTURE_H
#define VIDEO_CAPTURE_H

#include "../common.h"
#include "../config.h"
#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>
#include <string>
#include <memory>

class VideoCapture {
public:
    VideoCapture();
    ~VideoCapture();

    // Initialize with configuration
    bool Initialize(const AppConfig& config);

    // Open video source
    bool Open(VideoSourceType source_type, const std::string& source_path = "");

    // Close video source
    void Close();

    // Read next frame
    bool Read(cv::Mat& frame);

    // Get frame width
    int GetWidth() const;

    // Get frame height
    int GetHeight() const;

    // Get FPS
    double GetFPS() const;

    // Check if opened
    bool IsOpened() const;

    // Get current source type
    VideoSourceType GetSourceType() const { return source_type_; }

    // Get current source path
    std::string GetSourcePath() const { return source_path_; }

    // Set video resolution
    bool SetResolution(int width, int height);

    // Seek to frame (only for video files)
    bool Seek(int frame_number);

    // Get total frame count (only for video files)
    int GetFrameCount() const;

    // Get current frame position
    int GetFramePosition() const;

private:
    // Initialize camera (USB or CSI)
    bool InitCamera(const std::string& device_path);

    // Initialize RTSP stream
    bool InitRTSP(const std::string& rtsp_url);

    // Initialize video file
    bool InitVideoFile(const std::string& file_path);

    // Build GStreamer pipeline for RTSP
    std::string BuildRTSPPipeline(const std::string& rtsp_url);

    cv::VideoCapture capture_;
    VideoSourceType source_type_;
    std::string source_path_;
    bool is_opened_;

    int width_;
    int height_;
    double fps_;
};

#endif // VIDEO_CAPTURE_H
