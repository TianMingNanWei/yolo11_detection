cmake_minimum_required(VERSION 3.12)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

project(yolo11_detection VERSION 1.0.0)

# Project information
set(EXE_NAME "yolo11_detection_app")
set(PRODUCT $ENV{PRODUCT})

# Default to V2H if not specified
if(NOT PRODUCT)
    set(PRODUCT "V2H")
endif()

message(STATUS "Building YOLO11 Detection for platform: ${PRODUCT}")

# Set TVM root directory
set(TVM_ROOT $ENV{TVM_HOME})
if(NOT TVM_ROOT)
    message(WARNING "TVM_HOME not set, using default: /opt/drp-ai_tvm")
    set(TVM_ROOT "/opt/drp-ai_tvm")
endif()

# Include directories
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/include/drp_ai
    ${CMAKE_SOURCE_DIR}/include/video
    ${CMAKE_SOURCE_DIR}/include/threading
    ${CMAKE_SOURCE_DIR}/include/performance
    ${CMAKE_SOURCE_DIR}/include/web_server
    ${CMAKE_SOURCE_DIR}/third_party
)

# TVM includes
include_directories(
    ${TVM_ROOT}/include
    ${TVM_ROOT}/3rdparty/dlpack/include
    ${TVM_ROOT}/3rdparty/dmlc-core/include
    ${TVM_ROOT}/3rdparty/compiler-rt
)

# TVM runtime library
set(TVM_RUNTIME_LIB ${TVM_ROOT}/build_runtime/libtvm_runtime.so)

# Source files
set(SOURCES
    src/main.cpp
    src/drp_ai/yolo11_engine.cpp
    src/drp_ai/MeraDrpRuntimeWrapper.cpp
    src/drp_ai/PreRuntimeV2H.cpp
    src/video/video_capture.cpp
    src/performance/performance_monitor.cpp
)

# Platform-specific settings
if(PRODUCT STREQUAL "V2H")
    add_definitions(-DV2H)
    message(STATUS "Platform: V2H")
elseif(PRODUCT STREQUAL "V2N")
    add_definitions(-DV2H -DV2N)
    message(STATUS "Platform: V2N")
else()
    add_definitions(-DV2L)
    message(STATUS "Platform: V2L")
endif()

# Create executable
add_executable(${EXE_NAME} ${SOURCES})

# Find OpenCV
find_package(OpenCV REQUIRED)
if(OpenCV_FOUND)
    message(STATUS "OpenCV version: ${OpenCV_VERSION}")
    include_directories(${OpenCV_INCLUDE_DIRS})
    target_link_libraries(${EXE_NAME} ${OpenCV_LIBS})
endif()

# Link TVM runtime
target_link_libraries(${EXE_NAME} ${TVM_RUNTIME_LIB})

# System libraries
target_link_libraries(${EXE_NAME}
    pthread
    dl
    rt
    m
)

# GStreamer libraries (for RTSP support)
target_link_libraries(${EXE_NAME}
    gstreamer-1.0
    gstbase-1.0
    gstapp-1.0
    gobject-2.0
    glib-2.0
)

# Memory management libraries (for DRP-AI)
target_link_libraries(${EXE_NAME}
    mmngr
    mmngrbuf
)

# Graphics libraries (for display)
target_link_libraries(${EXE_NAME}
    EGL
    GLESv2
)

# OpenCV additional libraries
target_link_libraries(${EXE_NAME}
    opencv_imgcodecs
    opencv_imgproc
    opencv_core
    opencv_highgui
    opencv_videoio
)

# Image format libraries
target_link_libraries(${EXE_NAME}
    jpeg
    png16
    tiff
    webp
    z
)

# Build options
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -O3")
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -DNDEBUG")

# Installation
install(TARGETS ${EXE_NAME} DESTINATION bin)

# Print configuration summary
message(STATUS "")
message(STATUS "==================================================")
message(STATUS "YOLO11 Detection Application Build Configuration")
message(STATUS "==================================================")
message(STATUS "Build type:      ${CMAKE_BUILD_TYPE}")
message(STATUS "Platform:        ${PRODUCT}")
message(STATUS "Compiler:        ${CMAKE_CXX_COMPILER}")
message(STATUS "TVM root:        ${TVM_ROOT}")
message(STATUS "OpenCV version:  ${OpenCV_VERSION}")
message(STATUS "Install prefix:  ${CMAKE_INSTALL_PREFIX}")
message(STATUS "==================================================")
message(STATUS "")
