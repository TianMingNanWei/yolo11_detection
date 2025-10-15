#!/bin/bash
#
# Download Mongoose web server library
#

set -e

MONGOOSE_VERSION="7.13"
MONGOOSE_URL="https://raw.githubusercontent.com/cesanta/mongoose/master/mongoose.c"
MONGOOSE_HEADER_URL="https://raw.githubusercontent.com/cesanta/mongoose/master/mongoose.h"

THIRD_PARTY_DIR="../third_party"

echo "Downloading Mongoose web server library..."

mkdir -p "$THIRD_PARTY_DIR"

# Download mongoose.c
echo "Downloading mongoose.c..."
curl -L "$MONGOOSE_URL" -o "$THIRD_PARTY_DIR/mongoose.c"

# Download mongoose.h
echo "Downloading mongoose.h..."
curl -L "$MONGOOSE_HEADER_URL" -o "$THIRD_PARTY_DIR/mongoose.h"

echo "Mongoose downloaded successfully to $THIRD_PARTY_DIR"
echo "Files:"
ls -lh "$THIRD_PARTY_DIR"/mongoose.*
