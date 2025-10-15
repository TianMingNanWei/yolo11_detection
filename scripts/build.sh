#!/bin/bash
#
# Build script for YOLO26 Detection Application
#

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}YOLO26 Detection Application Build${NC}"
echo -e "${GREEN}========================================${NC}"

# Check environment
if [ -z "$TVM_HOME" ]; then
    echo -e "${YELLOW}Warning: TVM_HOME not set${NC}"
    echo -e "${YELLOW}Using default: /usr/share/drp-ai_tvm${NC}"
    export TVM_HOME=/usr/share/drp-ai_tvm
fi

if [ -z "$PRODUCT" ]; then
    echo -e "${YELLOW}Warning: PRODUCT not set${NC}"
    echo -e "${YELLOW}Using default: V2H${NC}"
    export PRODUCT=V2H
fi

echo ""
echo "Build Configuration:"
echo "  TVM_HOME: $TVM_HOME"
echo "  PRODUCT:  $PRODUCT"
echo ""

# Parse arguments
BUILD_TYPE="Release"
CLEAN=0
VERBOSE=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --debug)
            BUILD_TYPE="Debug"
            shift
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        --verbose)
            VERBOSE=1
            shift
            ;;
        --help)
            echo "Usage: $0 [options]"
            echo ""
            echo "Options:"
            echo "  --debug     Build in debug mode"
            echo "  --clean     Clean before building"
            echo "  --verbose   Verbose build output"
            echo "  --help      Show this help"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

# Clean if requested
if [ $CLEAN -eq 1 ]; then
    echo -e "${YELLOW}Cleaning build directory...${NC}"
    rm -rf build
fi

# Create build directory
mkdir -p build
cd build

# Configure
echo -e "${GREEN}Configuring CMake...${NC}"
cmake .. -DCMAKE_BUILD_TYPE=$BUILD_TYPE

# Build
echo -e "${GREEN}Building...${NC}"
if [ $VERBOSE -eq 1 ]; then
    make VERBOSE=1 -j$(nproc)
else
    make -j$(nproc)
fi

# Check if build succeeded
if [ $? -eq 0 ]; then
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}Build completed successfully!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "Executable: build/yolo26_detection_app"
    echo ""
    echo "To run:"
    echo "  cd build"
    echo "  ./yolo26_detection_app"
    echo ""
else
    echo -e "${RED}Build failed!${NC}"
    exit 1
fi
